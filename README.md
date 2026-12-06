# stock-desk

stock-desk answers questions about US public companies from their SEC filings and market data,
in a web page or over HTTP, and measures its filing answers against the
[FinanceBench](https://github.com/patronus-ai/financebench) benchmark. Each answer shows the
filing it used, its citations, where each figure came from (filing text, an XBRL fact or market
data) and, with tracing on, a link to its full trace in Arize Phoenix.

![The UI answering a question from a live 10-Q and market data](docs/images/ui.png)

What exists today:

- **RAG.** FinanceBench filings are split into 1000-character chunks, embedded with OpenAI
  `text-embedding-3-large`, and stored in PostgreSQL with pgvector (5 dev filings in
  `data_manifest.txt`, 79 held-out ones in `data_manifest_test.txt`). A question is answered by
  vector search over one filing (top 10 chunks, attached exhibits excluded), the full text of the
  first 5 distinct pages, and an LLM prompted to answer only from those pages: list the figures it
  uses with their pages, show any arithmetic, and end with an "Answer:" line, or reply "Not found
  in the filing." This is experiment 012 and the default (`ANSWER_MODE=rag`).
- **Agent** (`ANSWER_MODE=agent`, experiment 016). A LangGraph ReAct loop with two tools,
  `search_filings` (the retrieval above, on the question's filing only) and `calculate` (safe
  arithmetic). On the held-out test split it is more accurate than RAG (79.4% vs 71.9%, +7.5
  points, significant) at 2.3x the cost per question as measured with prompt caching (3.8x at list
  price without it). RAG stays the default until the judge is validated; see [Results](#results).
- **Routing** (`routing.py`). A question may come without a filing: one structured-output LLM
  call extracts the company, fiscal year, quarter and report type, which are matched against the
  ingested filings (normalized names, ticker aliases, fuzzy matching; latest year if none is
  named, the 10-K if no report type is). Ambiguous questions get the candidate filings back
  instead of a guess. The agent can also find and search other filings itself (`find_filings`).
- **Live SEC filings** (`edgar_source.py`, `live.py`, edgartools). A question about a filing
  that is not ingested (another company, a newer quarter, "the latest 10-Q") is routed to EDGAR:
  the filing is found by its own fiscal metadata, its sections are extracted and ingested, then
  answered, in about 10–20 s the first time. The agent also gets `get_financial_facts`, the XBRL
  facts the company reported, for standard statement items.
- **Market data** (`market.py`). The agent's `get_price_history` and `get_technical_indicators`
  (3-month return, moving averages, RSI, volatility) come from yfinance by default, or from the
  Alpha Vantage MCP server (see [Market data](#market-data) for why yfinance is the default).
- **UI** at `/`: one static page (no build step), dark mode. FinanceBench filings link to their
  PDF page; live filings link to the cited section.
- **Eval.** The 150 FinanceBench questions on those filings (30 dev, 120 held-out test) are
  answered by the same code the CLI and the service run, scored for retrieval, graded by an LLM
  judge against the gold answer, checked for groundedness, and compared with paired tests.
- **HTTP service** (FastAPI, Docker), with JSON logs and OpenTelemetry traces viewed in Arize
  Phoenix; **CI** with unit tests, a pgvector integration test and a gated eval against a
  committed baseline.

Accuracy is measured on FinanceBench only. Live filings and market data are product features,
checked by hand on a 10-question smoke set and a 5-question demo set
([results](#live-filings-and-market-data-checked-by-hand-not-benchmarked)).

## Architecture

```text
  data sources                     ingestion                        stored (Postgres + pgvector)
  FinanceBench PDFs ── make ingest ──► pages + exhibit cutoff ───►  filings, filing_pages
  SEC EDGAR (edgartools) ─ live / make fetch-edgar ─► sections ─►   (source = edgar; parts with
                                        └──► 1000-char chunks ──►    section name and order)
                                             embeddings ────────►   chunk table
  query time
  UI (/) ─┐                          ┌─ given doc_name: that filing (FinanceBench setting)
  /ask ───┼─► route the question ────┤─ ingested filing fits: use it
  CLI ────┘   (routing.py, live.py)  └─ nothing fits: find it on EDGAR, ingest, use it
                    │
                    ├─► rag.answer(): retrieval.expand on the filing ──► chat model
                    └─► agent.answer(): search_filings, calculate, and in the open setting
                         find_filings, get_financial_facts (EDGAR XBRL),
                         get_price_history / get_technical_indicators (yfinance or
                         Alpha Vantage MCP) ──► chat model (gpt-5.4-mini)
  answer + citations + figure sources + tokens/cost + trace id ──► spans ──► Arize Phoenix
  eval runner ──► judge (gpt-5.4) + retrieval hit + groundedness ──► results/<name>.json
```

Which data source answers what:

| Source | Used for | When |
|---|---|---|
| FinanceBench PDFs (ingested) | filing text, page citations | a `doc_name` is given (the benchmark), or routing finds the filing asked for among them |
| SEC EDGAR filings (edgartools) | filing text, section citations | open setting, when no ingested filing fits (unknown company, newer period, "latest"), or the agent searches one `find_filings` listed |
| SEC XBRL company facts | standard statement items | open-setting agent, `get_financial_facts` |
| Market data (yfinance; Alpha Vantage MCP opt-in) | prices, returns, moving averages, RSI, volatility | open-setting agent, share-price questions |

With a `doc_name` given (the given-filing setting), the agent's tools and prompt are experiment
016's, byte for byte (`test_given_setting_prompt_and_tools_are_byte_identical_to_016`), so every
FinanceBench result stands. The new tools exist only in the open setting.

| Module | Role |
|---|---|
| `ingestion/` | PDF to pages (with the exhibit cutoff) and chunks; writes pgvector and the pages tables |
| `retrieval/` | vector search on one filing (`naive`), full-page expansion (`expand`), exhibit filter |
| `rag.py`, `agent/` | the two answering modes; both take an optional shared chat model |
| `routing.py` | routes a question without a `doc_name` to an ingested filing (LLM extraction + deterministic matching) |
| `live.py`, `edgar_source.py`, `ingestion/edgar.py` | live SEC filings: EDGAR fallback routing, edgartools wrapper (filings, sections, XBRL facts), section ingestion |
| `market.py` | price history and indicators (yfinance or Alpha Vantage MCP), cached |
| `provenance.py`, `api/display.py`, `api/static/` | figure sources, citation links, tool-call summaries; the UI |
| `api/` | FastAPI service: `/`, `/ask`, `/health`, `/filings`, PDF and section views, one error body |
| `answer_format.py` | reads the final "Answer:" line, refusals and page citations; shared by the service and the evals |
| `evals/` | runner (concurrent; given filing or open), routing accuracy, metrics, judge, groundedness, paired stats, judge validation, CI gate |
| `observability.py`, `cost.py` | JSON logging and spans; the price table |

## Quickstart

Requires Python 3.12, [uv](https://docs.astral.sh/uv/), Docker and an OpenAI API key.

Keys and identities go in `.env` (from `.env.example`; never committed):

| Setting | Needed for | |
|---|---|---|
| `OPENAI_API_KEY` (required), `LLM_MODEL` | everything | `LLM_MODEL=gpt-5.4-mini` (set in `.env.example`) in all results |
| `EDGAR_IDENTITY` (optional) | live SEC filings and XBRL facts | `"Your Name your@email"`: the SEC requires a contact on every request (sent as the User-Agent); left unset, only ingested filings are used |
| `MARKET_DATA`, `ALPHA_VANTAGE_API_KEY` (optional) | the price tools | `yfinance` (default, no key) or `alphavantage` (needs the key) |
| `OTEL_EXPORTER_OTLP_ENDPOINT`, `PHOENIX_URL` (optional) | traces in Phoenix | after `make phoenix-up`, uncomment both (`http://localhost:6006`); the api container sets its own |
| `POSTGRES_PORT` (optional) | `make db-up` | host port, default 5432; if a local Postgres already uses it, set another and put the same port in `DATABASE_URL` |

```bash
git clone <this repo> stock-desk && cd stock-desk
cp .env.example .env   # set OPENAI_API_KEY (required); EDGAR_IDENTITY and the rest are optional
make install           # uv sync + pre-commit hooks (ruff check, ruff format, mypy --strict)
make db-up             # Postgres + pgvector in Docker on 127.0.0.1:5432 (POSTGRES_PORT), waits
                       # until healthy; Docker must be running
make fetch             # FinanceBench questions + the 5 PDFs in data_manifest.txt, into data/
make ingest            # create the tables if missing (the only step that runs DDL), then chunk, embed
                       # and store the PDFs in naive_1000_large (OpenAI embeddings API), and write
                       # each filing's page text and exhibit cutoff (filing_pages, filings)
make test              # unit tests (network blocked); make test-integration needs a pgvector DB
make phoenix-up        # optional: Arize Phoenix on http://localhost:6006 (then uncomment
                       # OTEL_EXPORTER_OTLP_ENDPOINT and PHOENIX_URL in .env)
make serve             # the UI on http://127.0.0.1:8000 (PORT=8001 if 8000 is taken)
```

Timings from a fresh clone (macOS, Docker image already pulled): `make install` 6 s, `make db-up`
5 s, `make fetch` 4 s (13 MB), `make test` 32 s. `make ingest` embeds the 5 dev filings (about
843k tokens, roughly $0.11 with `text-embedding-3-large`). Until it has run, `/filings` is empty
and `/ask` answers 404 for any `doc_name`.

`make init-db` adds the live-filing columns to a database ingested before they existed (the
service refuses to start against an old schema and says so).

Then ask a question about one filing:

```bash
make ask DOC=AMD_2022_10K Q="What was total revenue in 2022?"
```

Expected output (the wording can vary between runs, even at temperature 0):

```text
Figures:
- Total net revenue / total sales to external customers in 2022: $23,601 million (pages 47, 65)
- Consolidated net revenue summary for 2022: $23,601 million (page 47)

Answer: Total revenue in 2022 was $23,601 million.

Retrieved pages (AMD_2022_10K): 47, 66, 49, 48, 67
```

`DOC` is any `doc_name` in `data_manifest.txt`. Pages are zero-based PDF page indexes, the same
numbering FinanceBench uses for its evidence pages. Leave `DOC` out to have the question routed
to a filing first (it must then name the company, and the year unless the latest filing is meant):

```bash
make ask Q="What drove AMD's revenue change in FY22?"   # prints "Routed to AMD_2022_10K: ..." first
```

Add `ANSWER_MODE=agent` to answer with the LangGraph agent instead (`src/stockdesk/agent/`). It
calls `search_filings` (the retrieval pipeline above, on `DOC` only) and `calculate` (safe
arithmetic) up to `MAX_AGENT_STEPS=6` times, and the output also lists its tool calls. Without a
filing (the open setting) it also has `find_filings(company, year)`, and `search_filings` takes a
`doc_name`, so it can search several filings; the routed filing is its default. With a filing
given, its tools and prompt are experiment 016's, unchanged.

## Run as a service

```bash
make serve                         # uvicorn on 127.0.0.1:8000 (PORT=8001 to change)
docker compose up --build api      # or in Docker, next to Postgres (API_PORT if 8000 is taken)
```

`POST /ask` takes `question`, an optional `doc_name` and an optional `mode` (`rag` or `agent`;
default `ANSWER_MODE`). Without `doc_name`, the question is routed first: the response's
`doc_name` and `resolved_filing` (`company`, `fiscal_year`, `quarter`, `report_type`, `date`) say
which filing answered it, and its tokens and cost include the routing call. A question that
matches several filings is a 422 `ambiguous_filing` whose `details` list the candidates; one that
names no ingested company is a 422 `unresolved_filing`. `filings_searched` lists every filing
the agent searched; `pages_retrieved` and `citations` are `doc_name`'s. `GET /health` checks the database (503 when it is down); `GET /filings` lists the
ingested filings. OpenAPI docs are at `/docs`.

```bash
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "What was total revenue in 2022?", "doc_name": "AMD_2022_10K"}'
```

```json
{
  "request_id": "43d7301c31c84db8bb32df01910af5df",
  "mode": "rag",
  "model": "gpt-5.4-mini",
  "doc_name": "AMD_2022_10K",
  "resolved_filing": null,
  "answer": "Figures:\n- Total net revenue 2022: $23,601 million (page 47)\n...",
  "final_answer": "Total revenue in 2022 was $23,601 million.",
  "citations": [{"doc_name": "AMD_2022_10K", "page": 47}, {"doc_name": "AMD_2022_10K", "page": 67}],
  "pages_retrieved": [47, 66, 49, 48, 67],
  "filings_searched": ["AMD_2022_10K"],
  "tool_calls": [],
  "figure_sources": [{"figure": "$23,601 million", "source": "filing_text", "detail": "AMD_2022_10K page 47"}],
  "input_tokens": 3583,
  "cached_input_tokens": 0,
  "output_tokens": 71,
  "cost_usd": 0.00300675,
  "latency_ms": 5362.7,
  "trace_id": "69d6be464e8c442aae1ff77fea40cba6",
  "trace_url": "http://localhost:6006/redirects/traces/69d6be464e8c442aae1ff77fea40cba6"
}
```

`GET /` is the UI: a question box, RAG/agent toggle, an optional filing picker (`GET /filings`),
example questions, and the answer with its "Answer:" line highlighted, the filing used (on a 422,
the candidate filings as buttons that re-ask with that filing), citations, the agent's tool calls,
figure sources, cost, tokens, latency and a "view trace" link. Citations link to
`/pdfs/<doc_name>.pdf#page=N` (1-based) for FinanceBench filings (served read-only; the api
container mounts `data/pdfs` read-only) and to `/filings/<doc_name>/pages/<n>` (the cited section
part, linked to the filing on sec.gov) for live ones. `figure_sources` traces each number in the
answer to the first evidence that contains it, in order XBRL fact, market data, filing text,
calculation, the question (`provenance.py`, using the groundedness check's number matching);
anything else is "not traced" (usually the model's own arithmetic).

`citations` are the pages the answer cites that were retrieved (a cited page the model never saw
is dropped). Errors share one body, `{"error": {"code", "message", "request_id"}}`, and never
carry a stack trace: 404 unknown `doc_name`, 422 invalid request (without echoing the input) or no
single filing to route to, 502
the OpenAI API failed, 504 timeout (`API_REQUEST_TIMEOUT_S`, default 60), 503 database down. The
chat model, vector store and embedding client are built once at startup; the synchronous
answering code runs in a worker thread. `API_REQUEST_TIMEOUT_S` is a total deadline for the
request's work, not only a per-read timeout (`stockdesk.deadline`): every OpenAI chat and
embedding call goes through an HTTP transport that refuses to start one after the deadline and
cuts the timeouts of one in flight (and a body still trickling in) to the time left, and the
agent checks it before each tool call. A request past its deadline gets a 504, and its worker
thread fails its current call and starts no new one instead of running on (tested against a
stalling fake server). The CLIs (evals, re-judge, smoke sets) bound each answer and judge call
the same way (`CLI_CALL_DEADLINE_S`, default 300 s).
The service only checks the schema at startup; `make ingest` creates it. The image (`Dockerfile`) is `python:3.12-slim` with uv,
runs as a non-root user, and holds no data, results or `.env`.

**No authentication or rate limiting, by design.** The service is a demo for one trusted caller
on a private network: anyone who can reach the port can spend the OpenAI key. Put it behind a
gateway (auth, per-client quotas) before exposing it.

## Live SEC filings

```bash
make fetch-edgar TICKER=AAPL FORM=10-Q              # the latest; YEAR=2026 PERIOD=Q3 for another
make fetch-edgar TICKER=PEP FORM=8-K DATE=2026-05-30  # 8-Ks by date
```

Or nothing ahead of time: when `/ask` (or `make ask` without `DOC`) gets a question no ingested
filing fits, `live.resolve_live` finds the filing on EDGAR and ingests it before answering. It
fits when the year is named and matches, and the report type and quarter match where named; a
question naming no year means the latest filing, which is looked up on EDGAR. The company name
goes to a ticker through the SEC's ticker list (exact, then a clear fuzzy match; two close
matches are not guessed). The evals use the offline routing only, so no FinanceBench number
depends on EDGAR.

- **Fetching** is edgartools (`edgar_source.py` is the only module that calls it): it sends
  `EDGAR_IDENTITY`, stays under the SEC's rate limit, and caches responses on disk
  (`EDGAR_DATA_DIR`, default `~/.edgar`). No EDGAR client or HTML parser of our own.
- **Fiscal calendars:** a filing's fiscal year and period are its own XBRL `dei` facts
  (`DocumentFiscalYearFocus`, `DocumentFiscalPeriodFocus`) and its period of report, never inferred
  from dates: NVIDIA's quarter ended 2026-07-26 is fiscal 2027 Q2, Apple's ended 2026-06-27 is
  fiscal 2026 Q3. 8-Ks have no fiscal period and are matched by date.
- **Ingestion:** edgartools' section extraction (10-K items, 10-Q part/items), each section split
  at paragraph boundaries into parts of at most 6,000 characters. A part is a row of the pages
  table with its section's name and order, so page expansion sends whole parts and citations name
  the section. The filings row is marked `source = 'edgar'` with ticker, form, fiscal year and
  period, period of report, filing date, accession and URL. The row, the parts and the chunks are
  replaced in one transaction (delete-then-insert), so re-ingesting is idempotent and a failure
  leaves the old copy (integration test).
- **XBRL facts:** `get_financial_facts(ticker, concept, period)` reads the SEC's company facts
  through edgartools (standard names such as `revenue`, or a tag). A 10-Q tags a quarter's
  3-month and year-to-date figures, this year's and last year's, all with the same fiscal period,
  so the fact returned is the one whose duration fits the period (a quarter for Q1–Q4, a year for
  FY), then the latest period end; the reply states the exact dates it covers.
- **Tests** replay responses recorded from EDGAR (`tests/fixtures/edgar`, re-recorded with
  `uv run python scripts/record_edgar_fixtures.py`); unit tests never reach the network.

## Market data

The open-setting agent has `get_price_history(ticker, period | start, end)` and
`get_technical_indicators(ticker, [return_3mo, sma_20, sma_50, sma_200, rsi_14,
volatility_30d], as_of)`, behind one interface (`market.py`) with two backends:

- **yfinance + pandas-ta (default, `MARKET_DATA=yfinance`).** Daily split- and dividend-adjusted
  closes from Yahoo Finance, no key, years of history.
- **Alpha Vantage MCP server (`MARKET_DATA=alphavantage`).** Connected with
  `langchain-mcp-adapters` to `https://mcp.alphavantage.co/mcp` with `ALPHA_VANTAGE_API_KEY`. The
  server lists 133 tools; only `TIME_SERIES_DAILY` is called.

Why yfinance is the default: the free Alpha Vantage key allows **25 requests a day and 5 a
minute** (as reported by several sources; Alpha Vantage's own page was not checked), and on it
`outputsize=full` is premium, so only the **last 100 trading days** of **unadjusted** closes are
available: no 200-day average, no 1-year return, and splits distort returns. Rate limits and
premium-only requests come back as HTTP 200 with an error body, which the backend turns into a
tool error. At 2–3 calls per price question, 25 a day is about 10 questions, testing included.
yfinance is unofficial (it scrapes Yahoo), so it can break or be throttled; the interface lets
either be swapped in.

Indicators are computed locally with pandas-ta from the closes, so one request per ticker serves
every indicator and window: responses are cached in process per ticker for `MARKET_CACHE_TTL_S`
(default 900 s) over a 300-day lookback. Unit tests use a recorded yfinance history and a
recorded Alpha Vantage MCP reply, and check the indicators against their formulas.

## Data

Questions, document metadata and filing PDFs come from
[FinanceBench](https://github.com/patronus-ai/financebench) by Patronus AI, licensed
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (noncommercial use only).
Files are downloaded into `data/`, which is gitignored, from a pinned FinanceBench commit
(`FINANCEBENCH_COMMIT` in `src/stockdesk/data.py`, the data every result here used); the question
files are checked against their sha256. The PDFs to fetch are listed in
`data_manifest.txt`. If that file is missing, the script creates it from the documents with the
most questions.

`make fetch` runs the fetch script with no options. To change what it fetches:

```bash
uv run python scripts/fetch_data.py            # fetch what data_manifest.txt lists (= make fetch)
uv run python scripts/fetch_data.py --top 10   # rebuild the manifest from the 10 most-asked docs
uv run python scripts/fetch_data.py --force    # re-download everything
```

## Evaluation

```bash
make eval NAME=001_naive_1000          # 3 runs by default
make eval NAME=002_my_change RUNS=1    # a quicker single run
```

**Splits.** `dev` (default) is the 30 questions on the 5 filings in `data_manifest.txt`; every
experiment above was tuned on it. `test` is the other 120 FinanceBench questions, on 79 filings
listed in `data_manifest_test.txt` (10-Ks, 10-Qs, 8-Ks, earnings releases), held out for a final
check. The split is recorded in each results file.

```bash
make fetch SPLIT=test && make ingest SPLIT=test   # ~10,800 pages, ~50,000 chunks
make eval NAME=013_test_final SPLIT=test
```

**Settings: given filing vs open.** FinanceBench pairs each question with its filing. In the
*given-filing* setting (default; every result before 023) the `doc_name` is passed, and
retrieval is filtered to that filing. In the *open* setting (`make eval OPEN=1`) it is
withheld: each question is routed first (`routing.resolve`, the same call `/ask` makes without
a `doc_name`), then answered from the routed filing; the agent starts there and may search
others. A question routed to no single filing is recorded with a `routing: ...` error and counts
as wrong. Page hit counts only pages of the gold filing; latency, tokens and cost include the
routing call. Results files record `setting` and, per question, the `routing` outcome.

**Routing accuracy** (`make routing NAME=... SPLIT=all`, `evals/routing_eval.py`): each
question's routing call alone (no retrieval, answer or judge), scored against its gold
`doc_name` over all 84 ingested filings. An ambiguous result is a miss even when the gold filing
is among the candidates (counted separately). Prints every miss.

Each run answers every question of the split (30 on dev, 120 on test) with `stockdesk.rag.answer`
(or the agent, with `ANSWER_MODE=agent`), then:

- **Accuracy:** an LLM judge (`JUDGE_MODEL`, default `gpt-5.4`, stronger than the answering
  model) compares the answer to the gold answer. Numbers may differ by rounding (up to 1%),
  every part of a multi-part question must be right, and an answer that only says it was not
  found is wrong. A hedged answer is graded on its substantive part.
- **Evidence hit:** whether any gold evidence text fuzzy-matches a retrieved chunk. The runner also
  records page hit (whether any gold evidence page was retrieved). The two are the same number for
  every full-page config (011 on, and the test runs' final config), since the retrieved text is the
  whole page; the tables show evidence hit, with page hit in parentheses where it differs.
- **Refusal rate:** how often the answer is only "Not found in the filing."
- **Judge validation** (`evals/judge_validation.py`; labels pending): `make judge-sample` drew
  80 judge-graded answers from 013 and 016 (seed 0; 40 judged correct, 40 incorrect; refusals
  excluded, as the judge never sees them) into `results/judge_validation.csv`, with an empty
  `human_label` column. Once a human has labeled it, `make judge-score` reports agreement,
  Cohen's kappa, the confusion matrix and each verdict's precision (the sample is 50/50 by
  verdict, so agreement is not the judge's accuracy on all answers) into
  `results/judge_validation.json`.
- **Cost:** the answering model's recorded tokens at list price (`PRICES_PER_1M` in
  `src/stockdesk/cost.py`; cached input at its own price), per question (`cost_usd`) and averaged.
  Judge, query-rewrite and embedding calls are not included. The per-question costs quoted below
  are the same formula applied to older files' average tokens.
- **Groundedness** (`evals/groundedness.py`, version 2; does not change the metrics above): a
  number in the answer is grounded if it is on a retrieved page, in the question, or a
  `calculate` result whose inputs are grounded (rounding and million/billion scaling allowed;
  years, page numbers and list numbering ignored). The rest is split into the model's own
  arithmetic (built step by step from grounded figures the answer states, without `calculate`,
  within 0.1%), results of `calculate` on ungrounded inputs (e.g. a mis-copied figure), and
  invented figures (none of these). Citations of pages that were never retrieved are counted on
  their own; a claimed `calculate` result must match a call that ran. An answer with any
  untraceable number or failed citation or tool claim is flagged. Reported separately for
  correct and wrong answers. For results files written before these checks:
  `make grounded FILES="results/016_agent.json ..."` (reads the pages table; no RAG, agent or
  judge).

The defaults in `config.py` are experiment 012's config (agent settings: 016's). Each results file records the config
it ran with; set those values as environment variables to reproduce an earlier experiment
(its table must be ingested with the same `TABLE`, `EMBEDDING_MODEL` and chunking settings).

**Concurrency.** Within a run, `EVAL_CONCURRENCY` questions (default 4; `make eval CONCURRENCY=n`
overrides it) are
answered and judged at once; rate-limit and 5xx API errors are retried with exponential backoff.
Records keep question-id order, so files match a sequential run (`CONCURRENCY=1`) in shape. On
one dev run of 012's config, 4 workers took 27.6 s vs 107.0 s sequential (3.9x), with the same
pages for all 30 questions and the same accuracy (80.0% both; paired 0.0 [−10.0, +10.0]):
[sequential](results/runner_check_sequential.json), [concurrent](results/runner_check_concurrent.json).

Results go to `results/<NAME>.json` with the full config, the git commit, a dirty flag, the
FinanceBench commit and the questions file's sha256, every answer and the judge's reason. The runner refuses to overwrite an existing file unless you pass
`--force` (`uv run python -m stockdesk.evals.runner --name ... --force`).

## CI

`.github/workflows/ci.yml`, on every push and pull request:

- **test:** `make lint`, `make typecheck` (mypy `--strict` on `src/`) and `make test`. The unit
  tests cannot reach the network: `tests/conftest.py` blocks every socket connect and DNS lookup
  and replaces `OPENAI_API_KEY` with a dummy (psycopg's C client is outside that guard, but no
  unit test opens a database connection).
- **integration:** a pgvector service container; `make test-integration` ingests a 5-page
  fixture filing with a local hashing embedding model and checks retrieval end to end (ranking,
  exhibit exclusion, page text from the pages table, idempotent re-ingestion). No OpenAI calls.

`.github/workflows/eval.yml`, the **gated eval**, runs only on `workflow_dispatch` or on a pull
request labeled `run-eval`, with the `OPENAI_API_KEY` secret. It fetches and ingests the 5 dev
filings, then `make ci-eval` answers a fixed 10-question dev subset once and fails if accuracy is
more than `max_drop` (0.2) below `ci/eval_baseline.json` (70%, from 012: the questions with the
same outcome in all 3 runs, 2 per filing). The report is uploaded as an artifact.

Cost per gated run: embedding the 5 dev filings, 842.6k tokens (about $0.11, assuming $0.13 per
1M for `text-embedding-3-large`, which the price table does not hold); answering, 38.3k input
and 3.2k output tokens, $0.043 at list price with no cache hits (a local run measured $0.018 with
cache hits); and 10 judge calls to `gpt-5.4`, about 5.7k input tokens (counted with tiktoken,
before the structured-output schema), not priced here. About $0.15 plus the judge. A local run
took 11 s for the eval step and passed (70%).

## Observability

- **Logs:** the service writes one JSON object per line (`stockdesk.observability`), uvicorn's
  included. Each request logs one `request` line with `request_id`, method, path, status,
  latency, and for `/ask` the mode, doc_name, tokens, cost and pages retrieved, never the
  question, prompt, answer or keys. The CLIs log warnings (e.g. rate-limit retries) as plain text.
- **Traces:** OpenTelemetry spans, one trace per `/ask`: the request, routing, the EDGAR
  fetch, the agent, each retrieval, each model call and each tool call (search, XBRL, market
  data, with the market request itself nested under its tool). `TRACING=console` (default)
  prints one JSON span per line; `OTEL_EXPORTER_OTLP_ENDPOINT` (or `TRACING=otlp`) exports over
  OTLP/HTTP; `TRACING=off` disables them. The service traces; the evals only with `TRACING` set;
  the CLI and tests never.
- **Arize Phoenix** (`make phoenix-up`, http://localhost:6006) receives them. The spans carry
  OpenInference attributes, which Phoenix renders: span kind (CHAIN, LLM, AGENT, TOOL,
  RETRIEVER), model, token counts, cost (`llm.cost.*`, from `cost.py`), prompts and replies,
  tool arguments and results, and retrieved pages. The OpenInference LangChain instrumentor is
  not used, because it would add a second span for every model and tool call these spans already
  cover. Content on spans can be turned off with `TRACE_CONTENT=false` (counts stay); logs never
  carry it. `/ask` returns `trace_id` and `trace_url`, which the UI links. Phoenix runs without
  login, with its port bound to 127.0.0.1 and its telemetry off; turn auth on before exposing it.

![A /ask trace in Phoenix: routing, the agent, model calls, tool calls and a market request](docs/images/phoenix_trace.png)
- **Request ids:** an `X-Request-ID` header is accepted or generated, returned on every response
  and in every error body, and attached to logs and the request span.

## Results

### Held-out test (120 questions, 79 filings)

Day-1 config (001), final RAG config (012) and the agent (016), each evaluated on the test split
once (one eval of 3 runs each), with no decisions made on test. Accuracy: mean over the 3 runs, [95% bootstrap CI
over the 120 questions], ± run-to-run std. The run-to-run std is the spread across reruns of the
same questions (model and judge nondeterminism); it is not the score's uncertainty, the CI is.

| Run | Config | Accuracy [95% CI] ± run std | Evidence hit (page hit) | Refusal | Context chars |
|---|---|---|---|---|---|
| [014_test_baseline](results/014_test_baseline.json) | 001: naive, k=5, 3-small, prompt v1 | 38.1% [29.7–46.4] ± 1.3 | 47.5% (53.3%) | 40.0% ± 1.7 | 4.5k |
| [013_test_final](results/013_test_final.json) | 012: expand, k=10, 5 pages, no exhibits, 3-large, prompt v2 | 71.9% [64.2–79.4] ± 1.7 | 79.2% | 5.0% ± 0.8 | 15.5k |
| [022_test_agent](results/022_test_agent.json) | 016: agent (`search_filings` with 012's retrieval, `calculate`, ≤ 6 calls) | 79.4% [72.8–85.6] ± 1.7 | 90.3% ± 1.7 | 0.3% ± 0.5 | 27.3k |

Paired over the 120 questions, 013 − 014 is +33.9 points [95% CI +25.3 to +42.5]; 44 questions
up, 2 down; McNemar p < 0.001. The dev gain was +34.4, so the dev-tuned config held up on unseen
questions.

022 − 013 (agent vs RAG) is +7.5 points [95% CI +1.9 to +13.3]; 13 questions up, 3 down;
McNemar p = 0.021: significant, and close to the dev gap (+10.0, not significant at n = 30).
Evidence hit +11.1 [+5.3, +17.5] (17 / 2, p = 0.001). The agent reads more (6.2 distinct pages,
27.3k context chars vs 5.0 and 15.5k), but on dev the matched-context RAG baseline (021) closed
about 1 of its 10 points. Most wins are multi-input calculations (cash conversion cycle, DPO,
3-year EBITDA margin, PP&E growth); losses are 00215, 02024, 10136. Cost $0.0094 per question as
measured (49% of input tokens from the prompt cache; $0.0157 at list price without it) vs
~$0.0041 for RAG (012, dev). p50 latency 3.5 s, p95 5.8 s, with page text from the pages table;
step limit reached in 31 of 360 answers. Both rely on the same unvalidated judge (see Judge
validation).
Latency of 013 / 014 is left out. The two evals ran in parallel, and a cache bug inflated it further: page
text was parsed from the PDF at query time and cached for only 32 filings, fewer than the 79 test
filings, while questions run in id order, which interleaves filings. Nearly every question
re-parsed its PDF (82 misses per 120-question run, simulated), and p95 stayed at 12.5–13.9 s in all
three runs, with no warm-up. Page text and the exhibit cutoff are now written to a pages table at
ingestion and read with one indexed query per search. Retrieval is filtered to
the question's filing (single-document setting), so these numbers are not directly comparable
to FinanceBench results over a shared store of all filings.

### Given filing vs open

Every result above and below is in the *given-filing* setting (FinanceBench's: the question's
`doc_name` is passed). In the *open* setting it is withheld and each question is routed first
(see [Evaluation](#evaluation)). Routing was tuned on dev only (one prompt change, for a
forecast question); the 150-question run below was made once, after tuning stopped.

| Routing ([routing_all](results/routing_all.json), 84 filings) | Correct | Wrong filing | Ambiguous (gold among candidates) | Unresolved |
|---|---|---|---|---|
| dev (30) | 30 / 30 (100%) | 0 | 0 | 0 |
| test (120) | 101 / 120 (84.2%) | 11 | 5 (5) | 3 |
| all (150) | 131 / 150 (87.3%) | 11 | 5 (5) | 3 |

The 19 misses, all on test: 9 questions on an earnings release that name only the fiscal year
(MGM, Ulta, J&J, Amcor) go to that year's 10-K; 2 with no year go to the latest 10-K instead of a
later 10-Q (Pfizer 00283, 3M 01858); 4 are ambiguous between two same-year 8-Ks (PepsiCo, Foot
Locker), which the extraction has no date field to separate; 3 do not name the company (00288,
00601, 00822); 1 asks about 2019, which only the 2021 10-K covers (Pfizer 00702, ambiguous). Not
tuned on: the test split is held out.

| Dev (30 questions, 3 runs) | Given filing | Open | Open − given [95% CI] | Routing correct |
|---|---|---|---|---|
| RAG (012 / [023](results/023_open_rag.json)) | 73.3% [58.9–86.7] | 68.9% [53.3–83.3] | −4.4 [−11.1, +2.2] (0 up / 2 down, p = 0.50) | 98.9% |
| Agent (016 / [025](results/025_open_agent_queries.json)) | 83.3% [72.2–93.3] | 78.9% [66.7–90.0] | −4.4 [−11.1, +2.2] (1 up / 1 down, p = 1.0) | 98.9% |

Neither drop is significant at n = 30. RAG's evidence hit is −1.1 [−3.3, 0.0]: routing picks the
gold filing 89 of 90 times (00494, the Boeing forecast question, is ambiguous in one run), so
the rest is run-to-run variation. The open agent first lost 14.4 points
([024](results/024_open_agent.json): −14.4 [−27.8, −2.2], evidence hit −18.9) with routing 100%
right: given a `doc_name` argument, it often dropped the company and period from its queries
("customer concentration"; 10.6 words on average vs 12.8), and retrieval ranks on the query
alone. 025 tells it to write full
queries; it still searches less than 016 (1.2 vs 1.8 per question; evidence hit 80.0% vs 87.8%,
−7.8 [−16.7, 0.0]). Routing adds ~0.9 s p50 and ~$0.0005 per question (one call, ~540 input /
30 output tokens). The agent rarely leaves the routed filing on dev (`find_filings` 2 calls,
other-filing searches 3 in 90 answers), as expected for single-filing questions. The test split
has not been run in the open setting.

### Live filings and market data (checked by hand, not benchmarked)

No accuracy is claimed for these. The questions and expected answers (TODO: verified by hand)
are in `smoke/`, and each record keeps the routed filing, the answer, citations, figure sources
and tool calls (`make smoke FILE=... NAME=...`, open setting, agent).

- **Smoke set** ([smoke_edgar](results/smoke_edgar.json), `smoke/edgar_smoke.jsonl`): 10
  questions on Apple's fiscal 2026 Q3 10-Q, Microsoft's fiscal 2026 10-K and NVIDIA's fiscal 2027
  Q2 10-Q, asked without a filing. All 10 routed to the intended filing and answered; 9
  `get_financial_facts` calls, 6 searches, 3 `calculate`; p50 4.2 s, $0.0047 per question.
  Quarter questions got the quarter, not year-to-date (Apple Q3 revenue $109,417M, EPS $2.02).
  The file records commit `afe926b` as dirty: it ran with the 10-K section-name fix in the
  working tree, committed right after (`35f2365`). It predates the filter that keeps dates and
  IDs out of figure sources, so a few of its "figures" are date parts.
- **Demo set** ([demo_market](results/demo_market.json), `smoke/market_demo.jsonl`): 5 questions
  combining a filing with price action. All 5 answered with figures from XBRL or filing text and
  market data; Boeing's latest 10-K was fetched from EDGAR on demand. The first run
  ([demo_market_v1](results/demo_market_v1.json)) measured "since the 10-Q was filed" over the
  last 3 months instead, because the agent did not know the filing date; the routed filing now
  carries its period end and filing date, and the run above starts its windows there. p50 5.1 s,
  $0.0084 per question.

### Experiments (dev: 30 questions, 5 filings)

3 runs. Accuracy: mean, [95% bootstrap CI over the 30 questions], ± run-to-run std. Evidence hit
and refusal: mean ± run-to-run std. The CIs are about ±15 points wide: 30 questions cannot
separate most of these configs.

| Experiment | Retriever | Chunking | k | Accuracy [95% CI] ± run std | Evidence hit (page hit) | Refusal | Latency p50 / p95 |
|---|---|---|---|---|---|---|---|
| [001_naive_1000](results/001_naive_1000.json) | naive | 1000 / 200 overlap | 5 | 38.9% [22.2–55.6] ± 5.1 | 40.0% (50.0%) | 34.4% ± 5.1 | 1.38 s / 2.31 s |
| [002_k10](results/002_k10.json) | naive | 1000 / 200 overlap | 10 | 50.0% [34.4–65.6] ± 3.3 | 50.0% (63.3%) | 21.1% ± 1.9 | 1.43 s / 2.39 s |
| [003_dedup_k5](results/003_dedup_k5.json) | dedup (1 chunk/page) | 1000 / 200 overlap | 5 | 33.3% [17.8–50.0] ± 3.3 | 40.0% (53.3%) | 35.6% ± 1.9 | 1.33 s / 2.26 s |
| [004_dedup_k10](results/004_dedup_k10.json) | dedup (1 chunk/page) | 1000 / 200 overlap | 10 | 45.6% [30.0–61.1] ± 5.1 | 50.0% (66.7%) | 26.7% ± 0.0 | 1.48 s / 2.25 s |
| [005_expand_k10](results/005_expand_k10.json) | expand (full pages, max 5) | 1000 / 200 overlap | 10 | 54.4% [37.8–71.1] ± 5.1 | 56.7% (53.3%) | 20.0% ± 0.0 | 1.55 s / 4.41 s* |
| [005b_expand_k10_repeat](results/005b_expand_k10_repeat.json) | repeat of 005 (same code and config) | 1000 / 200 overlap | 10 | 48.9% [33.3–65.6] ± 1.9 | 56.7% (53.3%) | 20.0% ± 3.3 | 1.50 s / 4.59 s* |
| [006_expand_k10_p8](results/006_expand_k10_p8.json) | expand (full pages, max 8) | 1000 / 200 overlap | 10 | 56.7% [41.1–72.2] ± 3.3 | 63.3% | 20.0% ± 3.3 | 1.57 s / 4.23 s* |
| [007_expand_p5_noexhibits](results/007_expand_p5_noexhibits.json) | expand (full pages, max 5), exhibits excluded | 1000 / 200 overlap | 10 | 55.6% [38.9–72.2] ± 1.9 | 63.3% (60.0%) | 15.6% ± 1.9 | 1.51 s / 4.33 s* |
| [008_rewrite_multi](results/008_rewrite_multi.json) | 007 + multi-query rewriting (3 rewrites, RRF) | 1000 / 200 overlap | 10 per query | 54.4% [40.0–68.9] ± 13.5 | 64.4% ± 6.9 (63.3%) | 11.1% ± 5.1 | 4.48 s / 8.41 s* |
| [009_section_header](results/009_section_header.json) | 007 on section-header chunks | 1000 / 200 overlap, `[section]` header | 10 | 48.9% [33.3–64.4] ± 1.9 | 63.3% (60.0%) | 26.7% ± 3.3 | 1.10 s / 3.82 s* |
| [010_rerank](results/010_rerank.json) | 007 + cross-encoder re-ranking (bge-reranker-base, 30 candidates) | 1000 / 200 overlap | 30 → re-ranked | 45.6% [28.9–62.2] ± 1.9 | 43.3% | 34.4% ± 3.8 | 1.91 s / 5.36 s* |
| [011_large_embedding](results/011_large_embedding.json) | 007 on `text-embedding-3-large` (3072 dims) | 1000 / 200 overlap | 10 | 67.8% [52.2–82.2] ± 5.1 | 66.7% | 7.8% ± 1.9 | 1.21 s / 3.78 s* |
| [012_prompt_v2](results/012_prompt_v2.json) | 011 + answer prompt v2 (figures, steps, `Answer:` line) | 1000 / 200 overlap | 10 | 73.3% [58.9–86.7] ± 5.8 | 66.7% | 4.4% ± 1.9 | 1.87 s / 5.07 s* |
| [015_hybrid_bm25](results/015_hybrid_bm25.json) | 012 + BM25 hybrid (BM25 k=10, fused with RRF) | 1000 / 200 overlap | 10 + 10 BM25 | 61.1% [44.4–76.7] ± 3.8 | 56.7% | 6.7% ± 0.0 | 2.86 s / 7.07 s* |
| [016_agent](results/016_agent.json) | 012's retrieval as a LangGraph agent tool (`search_filings`, `calculate`, ≤ 6 calls) | 1000 / 200 overlap | 10 per search | 83.3% [72.2–93.3] ± 3.3 | 87.8% ± 3.8 | 0.0% ± 0.0 | 5.52 s / 10.59 s* |
| [017_agent_prefetch](results/017_agent_prefetch.json) | 016 + prefetch: the question verbatim searched before the first model call | 1000 / 200 overlap | 10 per search | 70.0% [55.6–83.3] ± 3.3 | 76.7% | 0.0% ± 0.0 | 3.28 s / 7.91 s* |
| [018_agent_checklist](results/018_agent_checklist.json) | 017 + evidence checklist (missing items must be searched) | 1000 / 200 overlap | 10 per search | 70.0% [55.6–83.3] ± 8.8 | 75.6% ± 5.1 | 0.0% ± 0.0 | 4.12 s / 8.99 s* |
| [019_agent_v2](results/019_agent_v2.json) | 016 + list tools (≤ 3 queries / 10 expressions per call), arithmetic discipline, short answer | 1000 / 200 overlap | 10 per query | 75.6% [61.1–87.8] ± 3.8 | 85.6% ± 1.9 | 1.1% ± 1.9 | 4.57 s / 8.17 s* |
| [020_agent_tools_v2](results/020_agent_tools_v2.json) | 016 + 019's list tools and arithmetic discipline, 016's full answer format | 1000 / 200 overlap | 10 per query | 77.8% [65.6–88.9] ± 5.1 | 83.3% ± 5.8 | 1.1% ± 1.9 | 5.13 s / 8.91 s* |
| [023_open_rag](results/023_open_rag.json) | 012, open setting (routed; 98.9% to the gold filing) | 1000 / 200 overlap | 10 | 68.9% [53.3–83.3] ± 3.8 | 65.6% ± 1.9 | 3.3% ± 0.0 | 3.11 s / 4.86 s |
| [024_open_agent](results/024_open_agent.json) | 016, open setting (`find_filings`, `search_filings(query, doc_name)`) | 1000 / 200 overlap | 10 per search | 68.9% [54.4–82.2] ± 10.2 | 68.9% ± 1.9 | 0.0% ± 0.0 | 5.24 s / 8.17 s |
| [025_open_agent_queries](results/025_open_agent_queries.json) | 024 + full search queries (company, period, line items) | 1000 / 200 overlap | 10 per search | 78.9% [66.7–90.0] ± 5.1 | 80.0% ± 8.8 | 0.0% ± 0.0 | 5.22 s / 8.20 s |
| [021_rag_8pages](results/021_rag_8pages.json) | 012 at 8 pages (the agent's context budget) | 1000 / 200 overlap | 10 | 74.4% [60.0–87.8] ± 5.1 | 76.7% | 0.0% ± 0.0 | 1.82 s / 2.98 s |

All experiments answer with `gpt-5.4-mini` and are judged by `gpt-5.4`; 001–010 embed with
`text-embedding-3-small`, 011 with `text-embedding-3-large`. \*p95 includes a cold start (the
first question per filing parsed its PDF; page text now comes from the pages table).
Hypotheses and example questions: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md). Code for rejected
experiments (rewriting, section headers, BM25, prefetch, checklist, list tools) is removed; each
entry there names the commit to reproduce it from, as does each results file's `git.commit`.

**Metrics v3:** an answer is a refusal if it is "Not found in the filing" alone, or if its final
"Answer:" line is (v3); hedged answers go to the judge. All results are rescored to v3 (v2 changed
9 of 720 records, v3 changed 4, all in 012).

**Comparisons** (`make compare FILES="a.json b.json"`, `stockdesk.evals.stats`): B − A paired
over the same questions, as [95% bootstrap CI] of per-question mean accuracy (10,000 resamples
of questions), questions up / down, and an exact McNemar test. Up / down and McNemar share one
binarization: a question is correct if correct in a majority of runs; up = only B gets it right,
down = only A does, so p follows from the counts shown. *Significant*: the CI excludes 0 and
p < 0.05. *Suggestive*: only the CI excludes 0. Accuracy unless stated.

| Comparison (B vs A) | Metric | B − A [95% CI] | Up / down | McNemar p | Verdict |
|---|---|---|---|---|---|
| 002 vs 001 | accuracy | +11.1 [+1.1, +22.2] | 5 / 1 | 0.219 | suggestive |
| 003 vs 001 | accuracy | −5.6 [−18.9, +7.8] | 2 / 3 | 1.000 | not significant |
| 004 vs 002 | accuracy | −4.4 [−15.6, +7.8] | 2 / 5 | 0.453 | not significant |
| 005 vs 002 | evidence hit | +6.7 [−10.0, +23.3] | 4 / 2 | 0.688 | not significant |
| 005b vs 005 | accuracy | −5.6 [−15.6, +3.3] | 1 / 2 | 1.000 | not significant |
| 006 vs 005 | evidence hit | +6.7 [0.0, +16.7] | 2 / 0 | 0.500 | not significant |
| 007 vs 005 | evidence hit | +6.7 [0.0, +16.7] | 2 / 0 | 0.500 | not significant |
| 008 vs 007 | accuracy | −1.1 [−10.0, +7.8] | 2 / 1 | 1.000 | not significant |
| 009 vs 007 | accuracy | −6.7 [−17.8, +3.3] | 3 / 2 | 1.000 | not significant |
| 010 vs 007 | evidence hit | −20.0 [−36.7, −3.3] | 1 / 7 | 0.070 | suggestive |
| 011 vs 007 | accuracy | +12.2 [+1.1, +25.6] | 5 / 0 | 0.062 | suggestive |
| 012 vs 011 | accuracy | +5.6 [−1.1, +13.3] | 3 / 0 | 0.250 | not significant |
| 015 vs 012 | accuracy | −12.2 [−24.4, −1.1] | 0 / 4 | 0.125 | suggestive |
| 016 vs 012 | accuracy | +10.0 [−2.2, +23.3] | 4 / 2 | 0.688 | promising, not significant |
| 016 vs 012 | evidence hit | +21.1 [+5.6, +37.8] | 8 / 1 | 0.039 | significant (unmatched page budget) |
| 017 vs 016 | accuracy | −13.3 [−23.3, −3.3] | 1 / 6 | 0.125 | suggestive |
| 018 vs 016 | accuracy | −13.3 [−22.2, −4.4] | 1 / 4 | 0.375 | suggestive |
| 019 vs 016 | accuracy | −7.8 [−18.9, +2.2] | 1 / 4 | 0.375 | not significant |
| 020 vs 016 | accuracy | −5.6 [−15.6, +4.4] | 2 / 3 | 1.000 | not significant |
| 020 vs 019 | accuracy | +2.2 [−7.8, +13.3] | 4 / 2 | 0.688 | not significant |
| 021 vs 012 | accuracy | +1.1 [−6.7, +11.1] | 1 / 1 | 1.000 | not significant |
| 021 vs 012 | evidence hit | +10.0 [0.0, +23.3] | 3 / 0 | 0.250 | not significant |
| 021 vs 016 | accuracy | −8.9 [−20.0, +2.2] | 1 / 3 | 0.625 | not significant |
| 021 vs 016 | evidence hit | −11.1 [−27.8, +4.4] | 2 / 6 | 0.289 | not significant |
| 023 vs 012 (open vs given) | accuracy | −4.4 [−11.1, +2.2] | 0 / 2 | 0.500 | not significant |
| 024 vs 016 (open vs given) | accuracy | −14.4 [−27.8, −2.2] | 2 / 5 | 0.453 | suggestive |
| 025 vs 024 | accuracy | +10.0 [−2.2, +23.3] | 4 / 1 | 0.375 | not significant |
| 025 vs 016 (open vs given) | accuracy | −4.4 [−11.1, +2.2] | 1 / 1 | 1.000 | not significant |
| 013 vs 014 (test) | accuracy | +33.9 [+25.3, +42.5] | 44 / 2 | < 0.001 | significant |
| 022 vs 013 (test) | accuracy | +7.5 [+1.9, +13.3] | 13 / 3 | 0.021 | significant |
| 022 vs 013 (test) | evidence hit | +11.1 [+5.3, +17.5] | 17 / 2 | 0.001 | significant |

Earlier versions judged changes against a "±7-point noise floor" taken from 005b. That was wrong:
it came from one rerun, it measured only rerun nondeterminism on the same 30 questions (not how
much a score depends on which questions are in the split), and it was used as a threshold without
a test. The comparisons below replace it.

- **002 (k=10) vs 001:** +11.1 [+1.1, +22.2], 5 up / 1 down, p = 0.22: suggestive. Evidence hit
  +3 questions, none lost. Adopted.
- **003 / 004 (one chunk per page):** −5.6 [−18.9, +7.8] vs 001 and −4.4 [−15.6, +7.8] vs 002;
  evidence unchanged. No gain, and same-page chunks are one split passage. Rejected.
- **005 (page expansion, 5 pages) vs 002:** evidence hit +6.7 [−10.0, +23.3] (4 up / 2 down),
  accuracy +4.4 [−5.6, +16.7]: not significant. Adopted for the mechanism (a passage split across
  chunks arrives whole); the cap cuts 3 gold pages.
- **005b (repeat of 005):** −5.6 [−15.6, +3.3] with identical retrieval: run-to-run variation, not
  a noise floor (see above).
- **006 (8 pages) vs 005:** evidence hit +6.7 [0.0, +16.7] (2 up / 0 down), at +47% context.
  Deferred.
- **007 (exhibits excluded) vs 005:** evidence hit +6.7 [0.0, +16.7] (2 up / 0 down), 006's
  evidence hit at 005's context; accuracy +1.1 [−7.8, +10.0]. Adopted.
- **008 (multi-query rewriting) vs 007:** −1.1 [−10.0, +7.8]; evidence hit +1.1 [−13.3, +15.6].
  No gain, run-to-run std 13.5, 3x latency. Rejected.
- **009 (section-header chunking) vs 007:** −6.7 [−17.8, +3.3], same evidence per question,
  refusals +11 points; headers dilute number-dense statement chunks. Rejected.
- **010 (cross-encoder re-ranking) vs 007:** evidence hit −20.0 [−36.7, −3.3] (1 up / 7 down,
  p = 0.07): suggestive; accuracy −10.0 [−26.7, +6.7]. Near-random on prose questions. Rejected;
  code removed.
- **011 (text-embedding-3-large) vs 007:** +12.2 [+1.1, +25.6], 5 up / 0 down, p = 0.06:
  suggestive. Refusals halved, no latency cost. Adopted.
- **012 (answer prompt v2) vs 011:** +5.6 [−1.1, +13.3], 3 up / 0 down, p = 0.25: not
  significant; identical retrieval, refusals 4.4%. Adopted; now the default config.
- **015 (BM25 + vector hybrid) vs 012:** −12.2 [−24.4, −1.1], 0 up / 4 down, p = 0.13:
  suggestive. Evidence hit −3 questions, none gained; BM25-only pages displace vector's 4th–5th
  pages. Rejected.
- **016 (LangGraph agent) vs 012:** +10.0 [−2.2, +23.3], 4 up / 2 down, p = 0.69: promising, not
  significant. Evidence hit +21.1 [+5.6, +37.8] (8 up / 1 down, p = 0.04, significant), but
  over all its searches' pages (6.1 distinct pages and 24.6k context chars vs 5.0 and 15.9k), so
  not at a matched budget; 021 is the matched baseline.
  ~$0.0127 vs ~$0.0041 per question at list price (3.1x, before prompt caching), p50 5.5 s vs
  1.9 s. No invented figures, but copying errors into `calculate` and cited calls that never ran.
  Stepping stone; not run on test.
- **017 / 018 (prefetch the verbatim question; + evidence checklist) vs 016:** −13.3 [−23.3, −3.3]
  (1 up / 6 down, p = 0.13) and −13.3 [−22.2, −4.4] (1 up / 4 down, p = 0.38): suggestive. The
  agent's own first query beats the verbatim one. Latency is decided by model calls (~2 s each),
  not retrieval. Rejected.
- **019 (agent v2: list tools, arithmetic discipline, short answer) vs 016:** −7.8 [−18.9, +2.2],
  1 up / 4 down, p = 0.38: not significant either way. p50 4.6 s vs 5.5 s, ~$0.0069 vs ~$0.0127
  per question. No copying errors (vs 3); the short format likely cuts reasoning on judgment
  questions. Rejected on direction; the data does not rule out no change.
- **020 (019's tools with 016's full answer format) vs 016:** −5.6 [−15.6, +4.4], 2 up / 3 down,
  p = 1.0: not significant. Vs 019: +2.2 [−7.8, +13.3]; it recovers judgment questions the short
  format lost (00222, 00723 0/3 → 2/3). ~$0.0089 per question at list price ($0.0075 with
  measured cache reads) vs ~$0.0127, p50 5.1 s vs 5.5 s; 0.3 `calculate` calls per question vs
  0.78. Not adopted; the agent defaults stay at 016.
- **021 (012 at 8 pages, the agent's context budget) vs 012:** +1.1 [−6.7, +11.1], 1 up / 1 down,
  p = 1.0; evidence hit +10.0 [0.0, +23.3] (3 / 0). Vs 016: −8.9 [−20.0, +2.2], 1 / 3, p = 0.63.
  At 22.4k context chars (agent 24.6k), more pages close about half the agent's evidence-hit gap
  but about 1 of its 10 accuracy points, so the agent's lead is not mostly extra context. Its
  wins over 021 are searches for a statement the question doesn't name (00678, Boeing gross
  margin: income statement, 3/3 vs 0/3; also 01028, 01079). $0.0053 per question at list price,
  p50 1.8 s. Not adopted: `MAX_PAGES` stays 5 (no accuracy gain for +41% context).
- **026 (016 + XBRL facts, `AGENT_XBRL=true`) vs 016, judge v3:** −4.4 [−13.3, +4.4], 2 up /
  2 down, p = 1.0: no measurable difference; 28 of 106 XBRL calls failed, mostly on invented
  concept names. Not adopted (details in EXPERIMENTS.md; judge v3, not comparable with the v1
  numbers above).
- **023 (RAG, open setting) vs 012:** −4.4 [−11.1, +2.2], 0 up / 2 down, p = 0.50; routed to the
  gold filing 89 / 90 times and evidence hit −1.1, so most of the gap is run-to-run variation
  on dev's 10-K questions (routing is weakest on earnings releases and 8-Ks, which dev lacks).
- **024 / 025 (agent, open setting) vs 016:** 024 −14.4 [−27.8, −2.2] (suggestive) with routing
  100% right: terse queries once the filing is an argument. 025 (full queries) −4.4 [−11.1,
  +2.2], not significant; +10.0 vs 024. 025's prompt adopted for the open setting.

### Groundedness (pooled over 3 runs; correct / wrong answers)

Regenerated with version 2 from the results files (`make grounded`; no API calls). Numbers are
shares of all numbers in the answers; the rest of 100% after grounded, own arithmetic and
invented is `calculate` on ungrounded inputs (agent only). Citations: share of answers citing a
page that was never retrieved.

| Run | Grounded | Own arithmetic | Invented | Cites unretrieved page | False `calculate` claim | Flagged |
|---|---|---|---|---|---|---|
| 012 (RAG, dev) | 80.6% / 86.7% | 18.1% / 10.4% | 1.3% / 2.9% | 12.1% / 4.2% | n/a | 45.5% / 33.3% |
| 021 (RAG, 8 pages, dev) | 80.9% / 84.6% | 16.8% / 15.4% | 2.3% / 0.0% | 11.9% / 0.0% | n/a | 41.8% / 26.1% |
| 016 (agent, dev) | 87.7% / 80.1% | 12.3% / 14.1% | 0.0% / 0.5% | 14.7% / 13.3% | 63.6% / 80.0% (11 / 5 claiming) | 50.7% / 80.0% |
| 020 (agent, tools v2, dev) | 88.4% / 90.9% | 10.0% / 3.0% | 1.2% / 2.0% | 18.6% / 5.0% | n/a (none claimed) | 55.7% / 35.0% |
| 022 (agent, test) | 92.7% / 93.8% | 6.4% / 4.2% | 0.8% / 1.1% | 13.3% / 23.0% | 15.6% / 60.0% (32 / 10 claiming) | 37.8% / 58.1% |

Invented figures are 0–3% of numbers: most untraceable numbers are the model's own arithmetic,
done without `calculate` (RAG has no tool, so its share is highest). Real inventions remain, e.g.
012 00720 ($54,578 million, on no page of the filing). In 016, `calculate` on mis-copied inputs
(03620: 11,212 for 11,512) now counts as ungrounded, so its wrong answers' grounded share falls
from 85.4% (version 1) to 80.1%. One answer in 7–8 cites a page it never retrieved, and on the
agent's test run that is more common in wrong answers (23.0% vs 13.3%). Flags still do not
separate correct from wrong answers well enough to replace the judge.

## Known limitations

- **Free tiers.** Alpha Vantage's free key: 25 requests a day, 5 a minute, 100 days of unadjusted
  prices (hence yfinance by default, which is unofficial and can break or be throttled). EDGAR:
  the SEC's fair-access limit (about 10 requests a second, kept by edgartools) and a required
  contact identity.
- **The parser's weak spots.** Section and text extraction is edgartools'. Tables come through as
  text, so retrieval and the model can misalign a figure with its column (year or segment);
  standard statement items are safer through `get_financial_facts`. Filings whose sections are
  not detected are stored as one "Full document" section, cited as such.
- **Figure sources are a lexical check.** A number is credited to the first source containing it
  after rounding, so a common small number ("3 months") can be credited to an XBRL fact, and the
  model's own arithmetic shows as "not traced".
- **Routing to EDGAR** needs the company to be named; a question without a year goes to the
  latest filing; 8-Ks are found by date only.
- **No authentication or rate limiting on the API** (see [Run as a service](#run-as-a-service)),
  and Phoenix runs without login on localhost.

## Roadmap

- **Phase 1: Ingestion + baseline RAG** (done)
- **Phase 2: Retrieval and eval** (done): eval runner, metrics, LLM judge, experiments 001–012
  and 015 (BM25 hybrid, rejected), and the held-out evaluation (accuracy 38.1% → 71.9% on 120
  unseen questions).
- **Phase 3: LangGraph agent** (done): `search_filings` as a tool, `calculate`, multi-step
  retrieval. Developed on dev, measured once on test (022).
  - 016 (done): minimal ReAct agent, `ANSWER_MODE=agent`; the agent defaults.
  - 017 / 018 (done, rejected): prefetch the verbatim question; + evidence checklist.
  - 019 (done, rejected): list tools, arithmetic discipline, short answer.
  - 020 (done, not adopted): list tools and arithmetic discipline with the full answer format.
  - 021 (done, rejected): RAG at the agent's context budget (8 pages).
  - 022 (done): 016 on test, 79.4% vs RAG's 71.9% (significant).
- **Document routing** (done on dev): `/ask`, the CLI and the agent take questions without a
  `doc_name`; routing accuracy 87.3% on all 150 questions; open setting on dev 023 (RAG) and 025
  (agent). Open setting on test: not run yet.
- **Phase 4: Eval quality** (in progress): groundedness checks (done, version 2), paired
  significance tests (done), gated eval in CI (done), judge validation against human labels
  (sample and scorer done, labels pending).
- **Phase 5: Service, observability and UI** (done): FastAPI service in Docker, JSON logs,
  OpenTelemetry traces and cost per request, a static UI at `/`, traces in Arize Phoenix.
- **Phase 6: Live data** (done; checked by hand, not benchmarked): live SEC filings and XBRL
  facts through edgartools, market data from yfinance or the Alpha Vantage MCP server.

## License

The code is released under the [MIT License](LICENSE). The FinanceBench data (questions, document
metadata and filing PDFs) is licensed separately under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) by Patronus AI and is not covered
by the code license. It is not included in this repository.
