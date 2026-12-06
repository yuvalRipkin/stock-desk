"""A minimal ReAct-style LangGraph agent that answers a question about one filing.

The graph loops between two nodes: "agent" (the LLM, with the tools bound) and "tools" (runs
the tool calls the LLM asked for). It ends when the LLM replies without tool calls. After
MAX_AGENT_STEPS tool calls, the LLM is told to stop and called once more with tool use turned
off, so it answers with what it has.

Two settings:
- Given filing (doc_name passed): the filing is bound per question. search_filings takes only a
  query, and every search runs on the question's doc_name, whatever arguments the model sends.
  Tools and prompt are those of experiment 016.
- Open (no doc_name): the agent also has find_filings(company, year), and search_filings takes
  a doc_name, so it can pick the filing itself and search several. If the question was routed
  first (stockdesk.routing), that filing is named in the prompt and is search_filings' default.

Every run records a timing breakdown: each model call, each search (embedding, DB query, page
loading) and each calculate call.
"""

import operator
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from stockdesk import deadline, live, market, routing
from stockdesk import observability as obs
from stockdesk.agent.calculate import calculate_tool
from stockdesk.answering import AnswerError, FilingNotFound, build_context
from stockdesk.config import get_settings
from stockdesk.prompts import (
    AGENT_LIMIT_MESSAGE,
    AGENT_PROMPT,
    AGENT_PROMPT_XBRL,
    agent_open_prompt,
)
from stockdesk.retrieval import get_retriever
from stockdesk.routing import FilingInfo
from stockdesk.timing import elapsed_ms, recording
from stockdesk.xbrl_concepts import CONCEPTS

# OpenAI tool schemas. search_filings has no doc_name parameter: the filing is not the model's
# choice.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_filings",
            "description": (
                "Search the filing for pages relevant to a query. Returns the full text of the "
                "best-matching pages, each headed by its page number."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to look for, phrased the way a 10-K phrases it.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Evaluate an arithmetic expression: numbers, + - * / **, parentheses, round() "
                "and abs(). Write numbers without thousands separators or units."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": 'e.g. "round((14694 - 13520) / 13520 * 100, 2)"',
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
]

# The open setting: search_filings takes a doc_name, and find_filings lists them.
FIND_FILINGS_TOOL = {
    "type": "function",
    "function": {
        "name": "find_filings",
        "description": (
            "List the ingested filings of a company, each with its doc_name, report type and "
            "fiscal period. Give a fiscal year to list only that year's filings."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "company": {"type": "string", "description": "Company name or ticker."},
                "year": {
                    "type": ["integer", "null"],
                    "description": "Fiscal year, e.g. 2022; null for every year.",
                },
            },
            "required": ["company", "year"],
            "additionalProperties": False,
        },
    },
}
OPEN_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_filings",
        "description": (
            "Search one filing for pages relevant to a query. Returns the full text of the "
            "best-matching pages, each headed by its page number."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": TOOLS[0]["function"]["parameters"]["properties"]["query"],  # type: ignore[index]
                "doc_name": {
                    "type": ["string", "null"],
                    "description": (
                        "The filing to search, as find_filings lists it; null for the filing "
                        "the question was matched to."
                    ),
                },
            },
            "required": ["query", "doc_name"],
            "additionalProperties": False,
        },
    },
}
FACTS_TOOL = {
    "type": "function",
    "function": {
        "name": "get_financial_facts",
        "description": (
            "Look up one XBRL fact a company reported to the SEC: a standard financial "
            "statement item for a fiscal period. Returns the value, unit, the XBRL tag, the "
            "exact period it covers and the filing it came from."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string", "description": "Ticker, e.g. AAPL."},
                "concept": {
                    "type": "string",
                    "description": (
                        "One of these standard names (what it means), or an XBRL tag such as "
                        "us-gaap:LongTermDebt: "
                        + "; ".join(f"{name} ({meaning})" for name, meaning in CONCEPTS.items())
                    ),
                },
                "period": {
                    "type": ["string", "null"],
                    "description": 'Fiscal period: "2024-FY" or "2025-Q2"; null for the latest.',
                },
            },
            "required": ["ticker", "concept", "period"],
            "additionalProperties": False,
        },
    },
}
PRICE_TOOL = {
    "type": "function",
    "function": {
        "name": "get_price_history",
        "description": (
            "Daily share prices of a ticker over a window: first and last close, the change "
            "in percent, high and low, and month-end closes, with the dates covered."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string", "description": "Ticker, e.g. NVDA."},
                "period": {
                    "type": ["string", "null"],
                    "enum": ["1mo", "3mo", "6mo", "1y", "2y", None],
                    "description": "A window ending today; ignored when start is given.",
                },
                "start": {"type": ["string", "null"], "description": "YYYY-MM-DD, or null."},
                "end": {"type": ["string", "null"], "description": "YYYY-MM-DD; null: today."},
            },
            "required": ["ticker", "period", "start", "end"],
            "additionalProperties": False,
        },
    },
}
INDICATORS_TOOL = {
    "type": "function",
    "function": {
        "name": "get_technical_indicators",
        "description": (
            "Technical indicators of a ticker from its daily closes, as of a date: return over "
            "the last 3 months, simple moving averages, RSI and annualized volatility."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "ticker": {"type": "string", "description": "Ticker, e.g. NVDA."},
                "indicators": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(market.INDICATORS)},
                    "description": "Which to compute.",
                },
                "as_of": {"type": ["string", "null"], "description": "YYYY-MM-DD; null: latest."},
            },
            "required": ["ticker", "indicators", "as_of"],
            "additionalProperties": False,
        },
    },
}
# AGENT_XBRL=true, given filing (experiment 026): get_financial_facts bound to the filing's
# company; the model picks the concept and, if not the filing's own, the fiscal period.
# Written out as it ran in 026, so improving the live tool (FACTS_TOOL) cannot change it.
GIVEN_FACTS_TOOL = {
    "type": "function",
    "function": {
        "name": "get_financial_facts",
        "description": (
            "Look up one XBRL fact a company reported to the SEC: a standard financial "
            "statement item for a fiscal period. Returns the value, unit, the XBRL tag, the "
            "exact period it covers and the filing it came from."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "concept": {
                    "type": "string",
                    "description": (
                        "A standard name: revenue, cost_of_revenue, gross_profit, "
                        "operating_income, net_income, earnings_per_share_diluted, "
                        "total_assets, total_liabilities, stockholders_equity, "
                        "cash_and_equivalents, long_term_debt, operating_cash_flow, capex, "
                        "free_cash_flow, dividends_paid, share_repurchases; or an XBRL tag "
                        "such as us-gaap:LongTermDebt."
                    ),
                },
                "period": {
                    "type": ["string", "null"],
                    "description": 'Fiscal period, e.g. "2021-FY"; null for the filing\'s own.',
                },
            },
            "required": ["concept", "period"],
            "additionalProperties": False,
        },
    },
}
XBRL_TOOLS = [*TOOLS, GIVEN_FACTS_TOOL]

OPEN_TOOLS = [
    FIND_FILINGS_TOOL,
    OPEN_SEARCH_TOOL,
    FACTS_TOOL,
    PRICE_TOOL,
    INDICATORS_TOOL,
    TOOLS[1],
]

LIMIT_REACHED = "Not run: tool call limit reached."


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]  # as the model sent them
    pages: list[int]  # pages returned, in rank order; empty unless a search
    result: str | None = None  # calculate's reply; None for searches (see pages)
    ms: float | None = None  # wall time of the call
    timing: dict[str, Any] | None = None  # searches: embed_ms, db_ms, pages_ms


@dataclass
class AgentResult:
    answer: str
    docs: list[Document]  # every page any search returned, once each, in first-seen order
    queries: list[str]  # searched, across all search_filings calls
    tool_calls: list[ToolCall]  # the calls that ran, in order
    steps: int  # tool calls the model made (at most MAX_AGENT_STEPS)
    llm_calls: int
    input_tokens: int  # incl. cache_read_tokens
    output_tokens: int
    cache_read_tokens: int  # input tokens served from OpenAI's prompt cache (billed at 10%)
    llm_usage: list[dict[str, int]]  # per LLM call: input_tokens, output_tokens, cache_read_tokens
    context_chars: int  # characters of search pages and tool results sent to the model
    timing: dict[str, Any]  # per-question breakdown, see timing_summary()


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    tool_calls: Annotated[list[ToolCall], operator.add]
    docs: Annotated[list[Document], operator.add]
    queries: Annotated[list[str], operator.add]
    model_ms: Annotated[list[float], operator.add]  # wall time of each model call


def search_filings(query: str, doc_name: str) -> tuple[str, list[Document], dict[str, Any]]:
    """Run the configured retrieval on doc_name. Returns (tool reply, pages, timing breakdown)."""
    settings = get_settings()
    with (
        obs.span(obs.RETRIEVAL_SPAN, retriever=settings.retriever, doc_name=doc_name) as s,
        recording() as timing,
    ):
        docs = get_retriever(settings.retriever)(query, doc_name, settings.retrieval_k)
        obs.set_attributes(s, k=settings.retrieval_k, pages=len(docs))
        obs.record_documents(s, query, docs)
    if not docs:
        raise FilingNotFound(f"no chunks found for doc '{doc_name}'. Has it been ingested?")
    return build_context(docs), docs, timing


def find_filings(company: str, year: int | None) -> str:
    """find_filings' reply: the company's ingested filings (of that year, if it has any)."""
    filings = routing.catalog()
    companies = routing.match_companies(company, {f.company for f in filings})
    if not companies:
        names = sorted({f.company_name for f in filings})
        reply = f"No company matches {company!r}. Companies with filings: {', '.join(names)}."
        more = live.edgar_listing(company, filings)
        if more:
            reply = f"No ingested filing of {company!r}. On EDGAR (search_filings fetches one on "
            reply += "first use):\n" + more
        return reply
    found = sorted((f for f in filings if f.company in companies), key=lambda f: f.doc_name)
    note = ""
    if year is not None:
        same_year = [f for f in found if f.fiscal_year == year]
        if same_year:
            found = same_year
        else:
            note = f"No filing for fiscal {year}; all filings of the company:\n"
    reply = note + "\n".join(f.describe() for f in found)
    more = live.edgar_listing(company, filings)  # empty unless EDGAR_IDENTITY is set
    if more:
        reply += "\nOn EDGAR, not ingested yet (search_filings fetches one on first use):\n" + more
    return reply


def _market_tool(name: str, args: Mapping[str, Any]) -> str:
    """A market-data tool's reply; bad arguments and data errors become "Error: ..."."""
    ticker = args.get("ticker")
    if not isinstance(ticker, str) or not ticker.strip():
        return f"Error: {name} needs a ticker."
    try:
        if name == "get_price_history":
            period, start, end = args.get("period"), args.get("start"), args.get("end")
            if not all(v is None or isinstance(v, str) for v in (period, start, end)):
                return "Error: period, start and end must be strings or null."
            return market.price_history(ticker, period, start, end)
        names, as_of = args.get("indicators"), args.get("as_of")
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            return "Error: indicators must be a list of names."
        if as_of is not None and not isinstance(as_of, str):
            return "Error: as_of must be YYYY-MM-DD or null."
        return market.technical_indicators(ticker, names, as_of)
    except AnswerError as e:  # unknown ticker, rate limit, no key, bad window
        return f"Error: {e}"


def _bound_facts(args: Mapping[str, Any], doc_name: str) -> str:
    """get_financial_facts bound to the question's filing (AGENT_XBRL): its company's ticker,
    and its own fiscal period unless the model names another."""
    concept, period = args.get("concept"), args.get("period")
    if not isinstance(concept, str) or not concept.strip():
        return "Error: get_financial_facts needs a concept."
    if period is not None and not isinstance(period, str):
        return 'Error: period must be like "2021-FY", or null.'
    try:
        ticker, own = live.filing_facts_binding(doc_name)
        # 026's config as it ran: plain errors (the live tool's explanations are not added)
        return live.financial_facts(ticker, concept, period or own, explain=False)
    except AnswerError as e:  # not found, or EDGAR not configured
        return f"Error: {e}"


def run_tool(
    call: Mapping[str, Any], doc_name: str | None, open_setting: bool = False, xbrl: bool = False
) -> tuple[str, ToolCall, list[Document], list[str]]:
    """Run one tool call; return (reply for the model, record, pages found, queries searched).

    doc_name: the question's filing (given setting) or search_filings' default (open setting,
    None if there is none). Bad arguments, unknown tools and, in the open setting, unknown
    filings become an "Error: ..." reply, so the model can retry.
    """
    deadline.check(f"tool {call['name']}")  # a request past its deadline starts no new work
    start = time.perf_counter()
    reply, record, docs, queries = _run_tool(call, doc_name, open_setting, xbrl)
    record.ms = elapsed_ms(start)
    return reply, record, docs, queries


def _run_tool(
    call: Mapping[str, Any], doc_name: str | None, open_setting: bool, xbrl: bool = False
) -> tuple[str, ToolCall, list[Document], list[str]]:
    name, args = call["name"], call.get("args") or {}
    record = ToolCall(name=name, args=args, pages=[])
    if name == "search_filings":
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            reply = "Error: search_filings needs a non-empty query string."
            return reply, record, [], []
        target = doc_name  # given setting: never args["doc_name"]
        if open_setting:
            target = args.get("doc_name") or doc_name
            if not isinstance(target, str):
                return "Error: pass a doc_name; find_filings lists them.", record, [], []
        assert target is not None
        try:
            reply, docs, timing = search_filings(query, target)
        except FilingNotFound:
            if not open_setting:
                raise  # the caller's filing: an error for the caller, not the model
            try:  # a live filing find_filings listed: ingest it, then search
                fetched = live.ensure_ingested(target)
            except AnswerError as e:
                return f"Error: could not fetch {target!r}: {e}", record, [], []
            if not fetched:
                reply = f"Error: unknown doc_name {target!r}; find_filings lists them."
                return reply, record, [], []
            reply, docs, timing = search_filings(query, target)
        record.pages = [d.metadata["page"] for d in docs]
        record.timing = timing
        return reply, record, docs, [query]
    if name in ("get_price_history", "get_technical_indicators") and open_setting:
        reply = _market_tool(name, args)
        record.result = reply
        return reply, record, [], []
    if name == "get_financial_facts" and open_setting:
        ticker, concept, period = args.get("ticker"), args.get("concept"), args.get("period")
        if not isinstance(ticker, str) or not isinstance(concept, str):
            reply = "Error: get_financial_facts needs a ticker and a concept."
        elif period is not None and not isinstance(period, str):
            reply = 'Error: period must be like "2024-FY" or "2025-Q2", or null.'
        else:
            try:
                reply = live.financial_facts(ticker, concept, period)
            except AnswerError as e:  # not found, or EDGAR not configured
                reply = f"Error: {e}"
        record.result = reply
        return reply, record, [], []
    if name == "find_filings" and open_setting:
        company, year = args.get("company"), args.get("year")
        if not isinstance(company, str) or not company.strip():
            reply = "Error: find_filings needs a company name."
        elif year is not None and not isinstance(year, int):
            reply = "Error: year must be a four-digit integer or null."
        else:
            reply = find_filings(company, year)
        record.result = reply
        return reply, record, [], []
    if name == "calculate":
        expression = args.get("expression")
        if not isinstance(expression, str):
            reply = "Error: calculate needs an expression string."
        else:
            reply = calculate_tool(expression)
        record.result = reply
        return reply, record, [], []
    if name == "get_financial_facts" and xbrl and not open_setting and doc_name:
        reply = _bound_facts(args, doc_name)
        record.result = reply
        return reply, record, [], []
    if xbrl and not open_setting:
        return (
            f"Error: unknown tool {name!r}; use search_filings, get_financial_facts or calculate.",
            record,
            [],
            [],
        )
    names = (
        "find_filings, search_filings, get_financial_facts, get_price_history, "
        "get_technical_indicators or calculate"
        if open_setting
        else "search_filings or calculate"
    )
    return f"Error: unknown tool {name!r}; use {names}.", record, [], []


def build_graph(
    llm: Any, doc_name: str | None, max_steps: int, open_setting: bool = False, xbrl: bool = False
) -> Any:
    """The compiled agent graph. llm is a chat model supporting bind_tools. doc_name: the
    question's filing, or in the open setting search_filings' default (may be None)."""
    model_name = get_settings().llm_model
    tools_schema = OPEN_TOOLS if open_setting else (XBRL_TOOLS if xbrl else TOOLS)
    with_tools = llm.bind_tools(tools_schema)
    without_tools = llm.bind_tools(tools_schema, tool_choice="none")  # the limit turn

    def agent(state: AgentState) -> dict[str, Any]:
        start = time.perf_counter()
        limit = len(state["tool_calls"]) >= max_steps
        with obs.span(obs.LLM_SPAN, mode="agent", tools_allowed=not limit) as s:
            if limit:
                stop = HumanMessage(AGENT_LIMIT_MESSAGE)
                sent = [*state["messages"], stop]
                reply = without_tools.invoke(sent)
            else:
                sent = state["messages"]
                reply = with_tools.invoke(sent)
            obs.record_llm_usage(s, model_name, getattr(reply, "usage_metadata", None))
            obs.record_llm_io(s, sent, reply)
            obs.set_attributes(s, tool_calls=len(getattr(reply, "tool_calls", None) or []))
        if limit:
            return {"messages": [stop, reply], "model_ms": [elapsed_ms(start)]}
        return {"messages": [reply], "model_ms": [elapsed_ms(start)]}

    def tools(state: AgentState) -> dict[str, Any]:
        remaining = max_steps - len(state["tool_calls"])
        update: dict[str, list[Any]] = {"messages": [], "tool_calls": [], "docs": [], "queries": []}
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)  # route() sends only tool-calling replies here
        for i, call in enumerate(last.tool_calls):
            if i >= remaining:  # every tool call still needs a reply
                reply = LIMIT_REACHED
            else:
                with obs.span(obs.TOOL_SPAN, tool=call["name"]) as s:
                    reply, record, docs, queries = run_tool(call, doc_name, open_setting, xbrl)
                    obs.set_attributes(s, pages=len(record.pages), ms=record.ms)
                    obs.record_tool(s, call["name"], call.get("args") or {}, reply)
                update["tool_calls"].append(record)
                update["docs"].extend(docs)
                update["queries"].extend(queries)
            update["messages"].append(
                ToolMessage(reply, tool_call_id=call["id"], name=call["name"])
            )
        return update

    def route(state: AgentState) -> str:
        last = state["messages"][-1]
        wants_tools = isinstance(last, AIMessage) and bool(last.tool_calls)
        return "tools" if wants_tools and len(state["tool_calls"]) < max_steps else END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, ["tools", END])
    graph.add_edge("tools", "agent")
    return graph.compile()


def call_usage(message: AIMessage) -> dict[str, int]:
    """Token usage of one LLM call; zeros where the API reported nothing."""
    usage: dict[str, Any] = dict(message.usage_metadata or {})
    return {
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "cache_read_tokens": (usage.get("input_token_details") or {}).get("cache_read", 0),
    }


def timing_summary(model_ms: list[float], tool_calls: list[ToolCall]) -> dict[str, Any]:
    """Per-question timing: model calls, searches (summed breakdown) and calculate calls."""
    searches = [
        (c, c.timing) for c in tool_calls if c.name == "search_filings" and c.timing is not None
    ]
    calcs = [c for c in tool_calls if c.name == "calculate"]

    def total(key: str) -> float:
        return float(sum(t.get(key, 0.0) for _, t in searches))

    return {
        "model_calls": len(model_ms),
        "model_ms": sum(model_ms),
        "model_call_ms": model_ms,
        "searches": len(searches),
        "search_calls": len(searches),
        "search_ms": sum(c.ms or 0.0 for c, _ in searches),
        "embed_ms": total("embed_ms"),
        "db_ms": total("db_ms"),
        "pages_ms": total("pages_ms"),
        "calculate_calls": len(calcs),
        "calculate_expressions": len(calcs),
        "calculate_ms": sum(c.ms or 0.0 for c in calcs),
    }


def unique_pages(docs: list[Document]) -> list[Document]:
    """One Document per (doc_name, page), keeping the first seen."""
    seen: dict[tuple[str | None, int], Document] = {}
    for doc in docs:
        seen.setdefault((doc.metadata.get("doc_name"), doc.metadata["page"]), doc)
    return list(seen.values())


def answer(
    question: str,
    doc_name: str | None = None,
    llm: Any = None,
    routed: FilingInfo | None = None,
) -> AgentResult:
    """Answer a question with the agent: about doc_name (given setting), or, with doc_name None,
    finding the filings itself (open setting), starting from `routed` if the question was routed.
    llm: a chat model to reuse (the service builds one at startup); by default one is built per
    call from the settings."""
    settings = get_settings()
    if not settings.llm_model:
        raise AnswerError("LLM_MODEL is not set. Add LLM_MODEL=<model name> to .env.")
    if doc_name is not None and routed is not None:
        raise AnswerError("pass doc_name (given filing) or routed (open setting), not both")
    if doc_name == "":  # checked before any model call; retrieval refuses it too
        raise AnswerError("doc_name is empty: pass a filing, or None to let the agent find it")

    if llm is None:
        llm = ChatOpenAI(
            model=settings.llm_model, temperature=0, **settings.openai_client_options()
        )
    max_steps = settings.max_agent_steps
    open_setting = doc_name is None
    if open_setting:
        default = routed.doc_name if routed else None
        graph = build_graph(llm, default, max_steps, open_setting=True)
        prompt = agent_open_prompt(routed.describe() if routed else None)
    else:
        xbrl = settings.agent_xbrl  # experiment 026; off: 016's tools and prompt
        graph = build_graph(llm, doc_name, max_steps, xbrl=xbrl)
        prompt = AGENT_PROMPT_XBRL if xbrl else AGENT_PROMPT
    messages = [SystemMessage(prompt), HumanMessage(f"Question: {question}")]
    with obs.span(obs.AGENT_SPAN, open_setting=open_setting, max_steps=max_steps) as s:
        state = graph.invoke(
            {"messages": messages, "tool_calls": [], "docs": [], "queries": [], "model_ms": []},
            # each step is an agent turn then a tools turn; plus the final answer and some slack
            {"recursion_limit": 2 * max_steps + 5},
        )
        final = [m for m in state["messages"] if isinstance(m, AIMessage)][-1]
        obs.record_io(s, question, final.text)
        obs.set_attributes(s, steps=len(state["tool_calls"]))

    messages = state["messages"]
    replies = [m for m in messages if isinstance(m, AIMessage)]
    usage = [call_usage(m) for m in replies]
    return AgentResult(
        answer=replies[-1].text,
        docs=unique_pages(state["docs"]),
        queries=state["queries"],
        tool_calls=state["tool_calls"],
        steps=len(state["tool_calls"]),
        llm_calls=len(replies),
        input_tokens=sum(u["input_tokens"] for u in usage),
        output_tokens=sum(u["output_tokens"] for u in usage),
        cache_read_tokens=sum(u["cache_read_tokens"] for u in usage),
        llm_usage=usage,
        context_chars=sum(len(m.text) for m in messages if isinstance(m, ToolMessage)),
        timing=timing_summary(state["model_ms"], state["tool_calls"]),
    )
