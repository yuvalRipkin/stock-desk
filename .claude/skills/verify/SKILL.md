---
name: verify
description: Check a change in StockDesk before calling it done or opening a PR. Use after any code change in src/, scripts/ or ci/.
---
Run these and fix what fails:

1. `uv sync`
2. `make lint` (ruff check + format check)
3. `make typecheck` (mypy)
4. `make test` (unit tests)
5. If you changed retrieval, ingestion or the agent and Postgres is available (`make db-up`): `make test-integration`

Don't run `make eval`, `make ci-eval`, `make judge-*` or anything that calls the OpenAI API without asking first: they cost money. If the change affects answer quality, say that the gated eval should run (label the PR `run-eval`).
