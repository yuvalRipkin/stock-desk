# dev (the tuning filings), test (held out) or all
SPLIT ?= dev

.PHONY: install db-up db-down serve fetch ingest pages ask eval ci-eval grounded compare judge-sample judge-score lint typecheck format test test-integration

install:
	uv sync
	uv run pre-commit install

db-up:
	docker compose up -d --wait postgres

# the HTTP service on :8000 (in Docker instead: docker compose up --build api)
serve:
	uv run uvicorn stockdesk.api.app:app --host 127.0.0.1 --port $(or $(PORT),8000) --no-access-log

db-down:
	docker compose down

fetch:
	uv run python scripts/fetch_data.py --split $(SPLIT)

ingest:
	uv run python -m stockdesk.ingestion.ingestion --split $(SPLIT)

# page text and exhibit cutoffs only, no embedding: backfills a database ingested before them
pages:
	uv run python -m stockdesk.ingestion.ingestion --split $(SPLIT) --pages-only

# ANSWER_MODE=agent answers with the LangGraph agent and prints its tool calls (make passes
# command-line variables to the recipe's environment, where the settings read it)
ask:
ifndef DOC
	$(error usage: make ask DOC=AMD_2022_10K Q="What was total revenue in 2022?" [ANSWER_MODE=agent])
endif
ifndef Q
	$(error usage: make ask DOC=AMD_2022_10K Q="What was total revenue in 2022?" [ANSWER_MODE=agent])
endif
	uv run python -m stockdesk.ask --doc $(DOC) "$(Q)"

RUNS ?= 3
CONCURRENCY ?= 4

eval:
ifndef NAME
	$(error usage: make eval NAME=001_naive_1000 [RUNS=3] [SPLIT=dev])
endif
	uv run python -m stockdesk.evals.runner --name $(NAME) --runs $(RUNS) --split $(SPLIT) --concurrency $(CONCURRENCY)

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
