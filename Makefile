# dev (the tuning filings), test (held out) or all
SPLIT ?= dev

.PHONY: install db-up phoenix-up db-down serve fetch ingest init-db fetch-edgar smoke ask eval routing ci-eval grounded compare judge-sample judge-score lint typecheck format test test-integration

install:
	uv sync
	uv run pre-commit install

db-up:
	docker compose up -d --wait postgres

# Arize Phoenix trace viewer on :6006 (set OTEL_EXPORTER_OTLP_ENDPOINT/PHOENIX_URL, see .env.example)
phoenix-up:
	docker compose up -d phoenix

# the HTTP service on :8000 (in Docker instead: docker compose up --build api)
serve:
	uv run uvicorn stockdesk.api.app:app --host 127.0.0.1 --port $(or $(PORT),8000) --no-access-log

db-down:
	docker compose down

fetch:
	uv run python scripts/fetch_data.py --split $(SPLIT)

ingest:
	uv run python -m stockdesk.ingestion.ingestion --split $(SPLIT)

# ANSWER_MODE=agent answers with the LangGraph agent and prints its tool calls (make passes
# command-line variables to the recipe's environment, where the settings read it)
# create or update the schema (tables, and columns added since) without ingesting anything
init-db:
	uv run python -c "from stockdesk.store import init_db; init_db()"

# one live SEC filing from EDGAR, ahead of time (needs EDGAR_IDENTITY):
# make fetch-edgar TICKER=AAPL FORM=10-Q [YEAR=2026] [PERIOD=Q3]; FORM=8-K [DATE=2026-07-31]
fetch-edgar:
ifndef TICKER
	$(error usage: make fetch-edgar TICKER=AAPL FORM=10-Q [YEAR=2026] [PERIOD=Q3] [DATE=YYYY-MM-DD] [FORCE=1])
endif
	uv run python -m stockdesk.ingestion.edgar --ticker $(TICKER) --form $(or $(FORM),10-K) $(if $(YEAR),--year $(YEAR)) $(if $(PERIOD),--period $(PERIOD)) $(if $(DATE),--date $(DATE)) $(if $(FORCE),--force)

# without DOC, the question is routed to a filing first
ask:
ifndef Q
	$(error usage: make ask Q="What was AMD's total revenue in FY2022?" [DOC=AMD_2022_10K] [ANSWER_MODE=agent])
endif
	uv run python -m stockdesk.ask $(if $(DOC),--doc $(DOC)) "$(Q)"

RUNS ?= 3
# OPEN=1: withhold doc_name, so each question is routed to a filing first (the open setting)

eval:
ifndef NAME
	$(error usage: make eval NAME=001_naive_1000 [RUNS=3] [SPLIT=dev] [CONCURRENCY=4] [OPEN=1])
endif
	uv run python -m stockdesk.evals.runner --name $(NAME) --runs $(RUNS) --split $(SPLIT) $(if $(CONCURRENCY),--concurrency $(CONCURRENCY)) $(if $(OPEN),--open)

# routing accuracy: each question routed without its doc_name (one LLM call each), vs gold
routing:
ifndef NAME
	$(error usage: make routing NAME=routing_v1 [SPLIT=dev|test|all])
endif
	uv run python -m stockdesk.evals.routing_eval --name $(NAME) --split $(SPLIT)

# a hand-written smoke or demo set through the /ask path (live filings, market data): answers
# with their routed filing, citations and figure sources; checked by hand, no judge
smoke:
ifndef FILE
	$(error usage: make smoke FILE=smoke/edgar_smoke.jsonl NAME=smoke_edgar [MODE=agent])
endif
	uv run python -m stockdesk.evals.smoke --file $(FILE) --name $(NAME) --mode $(or $(MODE),agent) $(if $(FORCE),--force)

# the gated CI eval: 10 dev questions, one run, vs ci/eval_baseline.json (real API calls)
ci-eval:
	uv run python -m stockdesk.evals.ci_eval run

# groundedness metrics for existing results files (reads the pages table; no RAG, agent or judge)
grounded:
ifndef FILES
	$(error usage: make grounded FILES="results/012_prompt_v2.json results/016_agent.json")
endif
	uv run python -m stockdesk.evals.groundedness $(FILES)

# 95% CIs over questions; with two files, B - A paired: bootstrap CI, questions up/down, McNemar
compare:
ifndef FILES
	$(error usage: make compare FILES="results/012_prompt_v2.json results/016_agent.json" [METRIC=correct])
endif
	uv run python -m stockdesk.evals.stats $(FILES) --metric $(or $(METRIC),correct)

# judge validation: write results/judge_validation.csv to label (refuses to overwrite labels),
# then score the labeled CSV into results/judge_validation.json
judge-sample:
	uv run python -m stockdesk.evals.judge_validation sample

judge-score:
	uv run python -m stockdesk.evals.judge_validation score

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest

# needs DATABASE_URL pointing at a pgvector database it may write to (creates and drops it_chunks)
test-integration:
	uv run pytest -m integration
