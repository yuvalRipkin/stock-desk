"""Tests for the LangGraph agent. The model and the retriever are fakes: no network, no DB."""

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from stockdesk import agent, prompts, routing
from stockdesk.agent import graph
from stockdesk.answering import AnswerError, FilingNotFound
from stockdesk.evals import runner
from stockdesk.evals.dataset import EvalCase
from stockdesk.evals.judge import Verdict
from stockdesk.prompts import AGENT_LIMIT_MESSAGE, AGENT_PROMPT


def reply(
    text: str = "", *calls: tuple[str, dict], tokens: tuple[int, int] = (10, 2), cached: int = 0
):
    """A scripted model reply with optional tool calls and token usage (cached: cache reads)."""
    return AIMessage(
        content=text,
        tool_calls=[
            {"name": name, "args": args, "id": f"call_{name}_{i}"}
            for i, (name, args) in enumerate(calls)
        ],
        usage_metadata={
            "input_tokens": tokens[0],
            "output_tokens": tokens[1],
            "total_tokens": sum(tokens),
            "input_token_details": {"cache_read": cached},
        },
    )


class ScriptedLLM:
    """Returns the scripted replies in order; records (tool_choice, messages) for each call."""

    def __init__(
        self,
        replies: list[AIMessage],
        events: list | None = None,
        tools: tuple[str, ...] = ("search_filings", "calculate"),
    ):
        self.tools = list(tools)  # the tool names bind_tools must receive
        self.replies = list(replies)
        self.calls: list[tuple[str | None, list]] = []
        self.events = events if events is not None else []  # shared with the fake search
        self.bound: list = []  # the tool schemas of each bind_tools call

    def bind_tools(self, tools, tool_choice=None):
        assert [t["function"]["name"] for t in tools] == self.tools
        self.bound.append(tools)
        llm = self

        class Bound:
            def invoke(self, messages):
                llm.calls.append((tool_choice, list(messages)))
                llm.events.append("model")
                if not llm.replies:
                    raise AssertionError("the model was called more often than scripted")
                return llm.replies.pop(0)

        return Bound()


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch):
    """run(replies, max_steps=6) -> (AgentResult, model, searches).

    searches are (query, doc_name, k); model.events is the order of "model" calls and
    ("search", query) calls.
    """
    searches: list[tuple[str, str | None, int | None]] = []
    events: list = []

    def fake_search(query: str, doc_name: str, k: int | None) -> list[Document]:
        searches.append((query, doc_name, k))
        events.append(("search", query))
        page = 10 * len(searches)  # pages 10, 11 for the 1st search, 20, 21 for the 2nd, ...
        docs = [
            Document(page_content=f"text of page {p}", metadata={"doc_name": doc_name, "page": p})
            for p in (page, page + 1)
        ]
        return docs

    monkeypatch.setattr(graph, "get_retriever", lambda name: fake_search)

    def _run(
        replies: list[AIMessage],
        max_steps: int = 6,
        doc_name: str | None = "DOC",
        routed=None,
    ):
        tools = ("search_filings", "calculate")
        if doc_name is None:
            tools = (
                "find_filings",
                "search_filings",
                "get_financial_facts",
                "get_price_history",
                "get_technical_indicators",
                "calculate",
            )
        llm = ScriptedLLM(replies, events, tools)
        settings = graph.get_settings().model_copy(
            update={
                "llm_model": "fake-model",
                "max_agent_steps": max_steps,
                "retrieval_k": 7,
            }
        )
        monkeypatch.setattr(graph, "get_settings", lambda: settings)
        monkeypatch.setattr(graph, "ChatOpenAI", lambda **kw: llm)
        result = agent.answer("What was revenue?", doc_name, routed=routed)
        assert not llm.replies, "the agent stopped before using every scripted reply"
        return result, llm, searches

    return _run


def tool_messages(messages: list) -> list[ToolMessage]:
    return [m for m in messages if isinstance(m, ToolMessage)]


def test_search_calculate_then_answer(run):
    result, llm, searches = run(
        [
            reply("", ("search_filings", {"query": "net sales"}), tokens=(100, 5)),
            reply(
                "",
                ("calculate", {"expression": "(120 - 100) / 100 * 100"}),
                tokens=(200, 6),
                cached=0,
            ),
            reply("Figures...\nAnswer: 20% (page 10)", tokens=(300, 40), cached=128),
        ]
    )

    assert result.answer == "Figures...\nAnswer: 20% (page 10)"
    assert searches == [("net sales", "DOC", 7)]
    assert [(c.name, c.args, c.pages, c.result) for c in result.tool_calls] == [
        ("search_filings", {"query": "net sales"}, [10, 11], None),
        ("calculate", {"expression": "(120 - 100) / 100 * 100"}, [], "20.0"),
    ]
    assert result.steps == 2
    assert result.llm_calls == 3
    assert (result.input_tokens, result.output_tokens) == (600, 51)
    assert result.cache_read_tokens == 128
    assert result.llm_usage == [
        {"input_tokens": 100, "output_tokens": 5, "cache_read_tokens": 0},
        {"input_tokens": 200, "output_tokens": 6, "cache_read_tokens": 0},
        {"input_tokens": 300, "output_tokens": 40, "cache_read_tokens": 128},
    ]
    assert [d.metadata["page"] for d in result.docs] == [10, 11]
    assert result.queries == ["net sales"]

    system, question = llm.calls[0][1]
    assert system.content == AGENT_PROMPT
    assert question.content == "Question: What was revenue?"
    # the model saw the search's pages with their numbers, then calculate's result
    replies = tool_messages(llm.calls[2][1])
    assert replies[0].content == "[page 10]\ntext of page 10\n\n[page 11]\ntext of page 11"
    assert replies[1].content == "20.0"
    assert result.context_chars == len(replies[0].content) + len(replies[1].content)
    assert all(choice is None for choice, _ in llm.calls)  # tools available on every turn


def test_pages_from_every_search_are_kept_once_each(run):
    result, _, searches = run(
        [
            reply("", ("search_filings", {"query": "balance sheet"})),
            reply("", ("search_filings", {"query": "total liabilities"})),
            reply("Answer: x"),
        ]
    )

    assert len(searches) == 2
    assert [d.metadata["page"] for d in result.docs] == [10, 11, 20, 21]
    assert result.queries == ["balance sheet", "total liabilities"]


# --- doc_name binding ---------------------------------------------------------------------------


def test_the_model_cannot_search_another_filing(run):
    result, _, searches = run(
        [
            reply(
                "",
                ("search_filings", {"query": "revenue", "doc_name": "OTHER_2022_10K"}),
                ("search_filings", {"query": "revenue", "doc": "OTHER_2022_10K", "k": 100}),
            ),
            reply("Answer: x"),
        ]
    )

    assert [(doc, k) for _, doc, k in searches] == [("DOC", 7), ("DOC", 7)]
    assert {d.metadata["doc_name"] for d in result.docs} == {"DOC"}
    # the attempt is still visible in the trace
    assert result.tool_calls[0].args["doc_name"] == "OTHER_2022_10K"


def test_search_tool_schema_has_no_doc_parameter():
    search_schema = graph.TOOLS[0]["function"]
    assert search_schema["name"] == "search_filings"
    assert list(search_schema["parameters"]["properties"]) == ["query"]
    assert search_schema["parameters"]["additionalProperties"] is False


def test_an_empty_doc_name_is_refused(run):
    with pytest.raises(AnswerError, match="doc_name"):
        run([], doc_name="")


# --- open setting (no doc_name) ----------------------------------------------------------------

CATALOG = [
    {"doc_name": d}
    for d in ("AMD_2015_10K", "AMD_2022_10K", "BOEING_2022_10K", "AMERICANEXPRESS_2022_10K")
]


@pytest.fixture
def catalog(monkeypatch):
    monkeypatch.setattr(routing, "list_filings", lambda: CATALOG)


def test_open_setting_finds_then_searches_several_filings(run, catalog):
    result, llm, searches = run(
        [
            reply("", ("find_filings", {"company": "Advanced Micro Devices", "year": None})),
            reply(
                "",
                ("search_filings", {"query": "revenue", "doc_name": "AMD_2022_10K"}),
                ("search_filings", {"query": "revenue", "doc_name": "AMD_2015_10K"}),
            ),
            reply("Answer: up (AMD_2022_10K, page 20)"),
        ],
        doc_name=None,
    )

    found = tool_messages(llm.calls[1][1])[0].content
    assert found == "AMD_2015_10K: AMD, 10-K, fiscal 2015\nAMD_2022_10K: AMD, 10-K, fiscal 2022"
    assert [doc for _, doc, _ in searches] == ["AMD_2022_10K", "AMD_2015_10K"]
    assert {d.metadata["doc_name"] for d in result.docs} == {"AMD_2022_10K", "AMD_2015_10K"}
    assert [c.name for c in result.tool_calls] == [
        "find_filings",
        "search_filings",
        "search_filings",
    ]
    assert result.timing["searches"] == 2
    assert llm.bound == [graph.OPEN_TOOLS, graph.OPEN_TOOLS]
    system = llm.calls[0][1][0].content
    assert system == prompts.agent_open_prompt(None) and "find_filings" in system


def test_open_setting_searches_the_routed_filing_by_default(run, catalog):
    routed = routing.parse_doc_name("BOEING_2022_10K")
    _, llm, searches = run(
        [
            reply("", ("search_filings", {"query": "backlog", "doc_name": None})),
            reply("Answer: x"),
        ],
        doc_name=None,
        routed=routed,
    )
    assert [doc for _, doc, _ in searches] == ["BOEING_2022_10K"]
    assert "BOEING_2022_10K: Boeing, 10-K, fiscal 2022" in llm.calls[0][1][0].content


def test_open_setting_errors_go_back_to_the_model(run, catalog, monkeypatch):

    def unknown_is_missing(name):
        def search(q, doc_name, k):
            if doc_name == "NOPE_2022_10K":
                raise FilingNotFound(doc_name)
            return [Document(page_content="x", metadata={"doc_name": doc_name, "page": 1})]

        return search

    monkeypatch.setattr(graph, "get_retriever", unknown_is_missing)
    _, llm, _ = run(
        [
            reply(
                "",
                ("search_filings", {"query": "revenue", "doc_name": None}),  # no default
                ("search_filings", {"query": "revenue", "doc_name": "NOPE_2022_10K"}),
                ("find_filings", {"company": "Initech", "year": None}),
                ("find_filings", {"company": "Boeing", "year": 2019}),
            ),
            reply("Answer: x"),
        ],
        doc_name=None,
    )
    replies = [m.content for m in tool_messages(llm.calls[-1][1])]
    assert replies[0] == "Error: pass a doc_name; find_filings lists them."
    assert replies[1] == "Error: unknown doc_name 'NOPE_2022_10K'; find_filings lists them."
    assert replies[2].startswith("No company matches 'Initech'. Companies with filings: AMD,")
    assert replies[3] == (
        "No filing for fiscal 2019; all filings of the company:\n"
        "BOEING_2022_10K: Boeing, 10-K, fiscal 2022"
    )


def test_find_filings_is_unknown_in_the_given_setting(run):
    _, llm, _ = run([reply("", ("find_filings", {"company": "AMD", "year": 2022})), reply("A")])
    content = tool_messages(llm.calls[-1][1])[0].content
    assert content == "Error: unknown tool 'find_filings'; use search_filings or calculate."


def test_doc_name_and_routed_are_exclusive(run):
    with pytest.raises(AnswerError, match="not both"):
        run([], routed=routing.parse_doc_name("AMD_2022_10K"))


# --- step limit ---------------------------------------------------------------------------------


def test_step_limit_forces_an_answer_without_tools(run):
    search = ("search_filings", {"query": "revenue"})
    result, llm, searches = run(
        [reply("", search), reply("", search), reply("Answer: best effort")], max_steps=2
    )

    assert len(searches) == 2
    assert result.steps == 2
    assert result.answer == "Answer: best effort"
    final_choice, final_messages = llm.calls[-1]
    assert final_choice == "none"  # tool use turned off for the last turn
    assert isinstance(final_messages[-1], HumanMessage)
    assert final_messages[-1].content == AGENT_LIMIT_MESSAGE


def test_step_limit_counts_parallel_tool_calls(run):
    result, llm, searches = run(
        [
            reply(
                "",
                ("search_filings", {"query": "a"}),
                ("calculate", {"expression": "1 + 1"}),
                ("search_filings", {"query": "c"}),
            ),
            reply("Answer: x"),
        ],
        max_steps=2,
    )

    assert [q for q, _, _ in searches] == ["a"]
    assert [c.name for c in result.tool_calls] == ["search_filings", "calculate"]
    assert result.steps == 2
    # every tool call got a reply; the one over the limit was not run
    replies = tool_messages(llm.calls[-1][1])
    assert [m.tool_call_id for m in replies] == [
        "call_search_filings_0",
        "call_calculate_1",
        "call_search_filings_2",
    ]
    assert replies[2].content == graph.LIMIT_REACHED
    assert llm.calls[-1][0] == "none"


def test_answer_without_tools_is_allowed_under_the_limit(run):
    result, llm, searches = run([reply("Not found in the filing.")])

    assert searches == []
    assert result.steps == 0
    assert result.docs == []
    assert len(llm.calls) == 1


# --- bad tool calls -----------------------------------------------------------------------------


def test_bad_tool_calls_get_an_error_reply_not_a_crash(run):
    result, llm, searches = run(
        [
            reply(
                "",
                ("search_filings", {}),
                ("calculate", {"expression": "__import__('os').system('echo pwned')"}),
                ("delete_files", {"path": "/"}),
            ),
            reply("Answer: x"),
        ]
    )

    assert searches == []
    contents = [m.content for m in tool_messages(llm.calls[-1][1])]
    assert all(c.startswith("Error: ") for c in contents)
    assert "unknown tool 'delete_files'" in contents[2]
    assert result.steps == 3


def test_a_filing_with_no_chunks_raises(run, monkeypatch):
    monkeypatch.setattr(graph, "get_retriever", lambda name: lambda q, d, k: [])
    with pytest.raises(AnswerError, match="no chunks"):
        run([reply("", ("search_filings", {"query": "revenue"}))])


def test_binds_the_tools_and_the_agent_prompt(run):
    _, llm, _ = run([reply("Answer: x")])

    assert llm.bound == [graph.TOOLS, graph.TOOLS]
    assert llm.calls[0][1][0].content == AGENT_PROMPT


# --- timing -------------------------------------------------------------------------------------


def test_timing_fields_are_recorded(run):
    result, _, _ = run(
        [
            reply("", ("search_filings", {"query": "net sales"})),
            reply("", ("calculate", {"expression": "1 + 1"})),
            reply("Answer: 2"),
        ]
    )

    t = result.timing
    assert t["model_calls"] == 3
    assert len(t["model_call_ms"]) == 3
    assert t["model_ms"] == pytest.approx(sum(t["model_call_ms"]))
    assert (t["searches"], t["calculate_calls"]) == (1, 1)
    for key in ("search_ms", "embed_ms", "db_ms", "pages_ms", "calculate_ms"):
        assert t[key] >= 0
    assert all(c.ms is not None and c.ms >= 0 for c in result.tool_calls)
    searches = [c for c in result.tool_calls if c.name == "search_filings"]
    assert all(isinstance(c.timing, dict) for c in searches)


def test_search_timing_breaks_down_embedding_db_and_pages(monkeypatch):
    """Through the real expand/naive retrievers, with the store and PDF reader faked."""
    from stockdesk.retrieval import expand, naive
    from stockdesk.retrieval import pages as pages_module

    hit = Document(page_content="chunk", metadata={"doc_name": "DOC", "page": 4})
    store = type(
        "FakeStore",
        (),
        {
            "embeddings": type("E", (), {"embed_query": lambda self, q: [0.0]})(),
            "similarity_search_by_vector": lambda self, e, k, filter: [hit],
        },
    )()
    settings = graph.get_settings().model_copy(
        update={
            "retriever": "expand",
            "exclude_exhibits": False,
        }
    )
    for module in (graph, expand, naive):
        monkeypatch.setattr(module, "get_settings", lambda: settings)
    monkeypatch.setattr(naive, "get_store", lambda: store)
    monkeypatch.setattr(pages_module, "read_pages", lambda name, pages=None: {4: "full page"})
    monkeypatch.setattr(pages_module, "read_sections", lambda name, pages: {})

    context, docs, timing = graph.search_filings("q", "DOC")

    assert {"embed_ms", "db_ms", "pages_ms"} <= timing.keys()
    assert "pdf_parse" not in timing  # page text comes from the pages table, never the PDF
    assert docs[0].page_content == "full page" and "full page" in context


# --- runner -------------------------------------------------------------------------------------


TIMING = {
    "model_calls": 3,
    "model_ms": 3000.0,
    "model_call_ms": [1000.0, 1000.0, 1000.0],
    "searches": 2,
    "search_ms": 400.0,
    "embed_ms": 300.0,
    "db_ms": 60.0,
    "pages_ms": 40.0,
    "calculate_calls": 0,
    "calculate_ms": 0.0,
}


def test_runner_records_the_agent_trace_and_scores_all_searched_pages(monkeypatch):
    docs = [
        Document(page_content="Revenue was 42.", metadata={"doc_name": "DOC", "page": 3}),
        Document(page_content="Costs were 7.", metadata={"doc_name": "DOC", "page": 9}),
    ]
    result = agent.AgentResult(
        answer="Answer: 42 (page 9)",
        docs=docs,
        queries=["revenue", "costs"],
        tool_calls=[
            agent.ToolCall("search_filings", {"query": "revenue"}, [3]),
            agent.ToolCall("search_filings", {"query": "costs"}, [9]),
        ],
        steps=2,
        llm_calls=3,
        input_tokens=900,
        output_tokens=80,
        cache_read_tokens=512,
        llm_usage=[
            {"input_tokens": 200, "output_tokens": 20, "cache_read_tokens": 0},
            {"input_tokens": 700, "output_tokens": 60, "cache_read_tokens": 512},
        ],
        context_chars=123,
        timing=TIMING,
    )
    settings = runner.get_settings().model_copy(update={"answer_mode": "agent"})
    monkeypatch.setattr(runner, "get_settings", lambda: settings)
    monkeypatch.setattr(runner.agent, "answer", lambda q, d: result)
    monkeypatch.setattr(runner.rag, "answer", lambda q, d: pytest.fail("used the RAG path"))
    monkeypatch.setattr(runner, "judge", lambda q, g, a: Verdict(correct=True, reason="ok"))
    case = EvalCase(
        id="q1",
        doc_name="DOC",
        question="Revenue?",
        gold_answer="42",
        evidence_pages=[9],  # found by the second search only
        evidence_texts=["Costs were 7."],
    )

    record = runner.evaluate_case(case)

    assert record.error is None
    assert record.retrieved_pages == [3, 9]
    assert record.page_hit and record.evidence_hit
    assert record.steps == 2
    no_timing = {"result": None, "ms": None, "timing": None}
    assert record.tool_calls == [
        {"name": "search_filings", "args": {"query": "revenue"}, "pages": [3], **no_timing},
        {"name": "search_filings", "args": {"query": "costs"}, "pages": [9], **no_timing},
    ]
    assert (record.input_tokens, record.output_tokens) == (900, 80)
    assert record.cache_read_tokens == 512
    assert record.llm_usage == result.llm_usage
    assert record.timing == TIMING
    assert record.context_chars == 123
    assert record.queries == ["revenue", "costs"]


# --- the given-filing setting is frozen -------------------------------------------------------

# sha256 of the agent prompt and tool schemas every FinanceBench agent result (016-022) ran with,
# taken from commit 52ef969. New tools and prompt text belong to the open setting only.
GIVEN_PROMPT_SHA256 = "82d57efc5406db6e3e4a32175b13662e4463686be82f0d86a82c5fa139cc82d0"
GIVEN_TOOLS_SHA256 = "aae08cd1fc25b0d6483b52190b326b87cb3ac2c440c6f6428419190457207637"


def test_given_setting_prompt_and_tools_are_byte_identical_to_016():
    import hashlib
    import json

    def sha(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    assert sha(AGENT_PROMPT) == GIVEN_PROMPT_SHA256
    assert sha(json.dumps(graph.TOOLS, sort_keys=True)) == GIVEN_TOOLS_SHA256
