"""Application settings loaded from environment variables and .env.

Everything that defines an experiment (table, models, chunking, retrieval) lives here, so a
run's config can be saved alongside its results with `get_settings().experiment_config()`.
"""

from functools import cache
from typing import Any, Literal

from pydantic import Field, SecretStr, computed_field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Output dimension of each known embedding model (we never request shortened vectors); the
# EMBEDDING_DIM of a config is looked up here, so a new model must be added.
EMBEDDING_DIMS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}
# Retries the OpenAI client makes itself, each attempt bounded by API_REQUEST_TIMEOUT_S. The
# eval runner retries rate limits on top of this with its own backoff.
OPENAI_MAX_RETRIES = 1


class Settings(BaseSettings):
    """All settings; each field is read from the env var of the same name in upper case."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Infrastructure / secrets
    database_url: str = "postgresql+psycopg://stockdesk:change-me@localhost:5432/stockdesk"
    openai_api_key: SecretStr | None = None
    log_level: str = "INFO"
    # HTTP service (stockdesk.api); not part of an experiment's config
    api_request_timeout_s: float = Field(default=60.0, gt=0)  # /ask: 504; per OpenAI call
    eval_concurrency: int = Field(default=4, ge=1)  # evals.runner: questions answered at once
    # CLIs (evals, re-judge, smoke): total time for one judge call or one question's answer,
    # beyond the OpenAI client's per-read timeout (stockdesk.deadline)
    cli_call_deadline_s: float = Field(default=300.0, gt=0)
    # SEC EDGAR (stockdesk.edgar_source): "Name email", sent as the User-Agent the SEC requires
    edgar_identity: str | None = None
    edgar_data_dir: str | None = None  # edgartools' HTTP cache; default ~/.edgar
    # market data for the open-setting agent (stockdesk.market)
    market_data: Literal["yfinance", "alphavantage"] = "yfinance"
    alpha_vantage_api_key: SecretStr | None = None  # MARKET_DATA=alphavantage (its MCP server)
    market_cache_ttl_s: float = Field(default=900.0, ge=0)  # repeat questions cost no request
    # tracing (stockdesk.observability): console | otlp | off; default otlp with an endpoint
    tracing: str | None = None
    otel_exporter_otlp_endpoint: str | None = None  # base URL, e.g. Phoenix: http://localhost:6006
    trace_content: bool = True  # prompts, replies and tool I/O on spans (never in logs)
    phoenix_project_name: str = "stockdesk"
    # the trace viewer's base URL, for /ask's trace_url (e.g. http://localhost:6006); None: no link
    phoenix_url: str | None = None

    # Experiment config. Defaults are experiment 012 (RAG) and 016 (agent settings).
    table: str = "naive_1000_large"
    embedding_model: str = "text-embedding-3-large"
    llm_model: str | None = None
    judge_model: str = "gpt-5.4"  # grades answers; stronger than llm_model on purpose
    chunk_size: int = 1000
    chunk_overlap: int = 200
    retrieval_k: int = 10
    retriever: Literal["naive", "expand"] = "expand"
    max_pages: int = Field(default=5, ge=1)  # expand: full pages sent to the LLM
    exclude_exhibits: bool = True  # skip pages from the first attached exhibit on
    answer_prompt: Literal["v1", "v2"] = "v2"  # prompts.ANSWER_PROMPTS; v2: figures, steps, Answer:
    answer_mode: Literal["rag", "agent"] = "rag"  # agent: LangGraph tool loop (stockdesk.agent)
    max_agent_steps: int = Field(default=6, ge=1)  # agent: tool calls per question
    # agent, given filing: also get_financial_facts (the filing's company's XBRL facts, via
    # EDGAR); experiment 026. Off: the agent is 016's, byte for byte.
    agent_xbrl: bool = False

    @model_validator(mode="after")
    def check_consistency(self) -> "Settings":
        if self.embedding_model not in EMBEDDING_DIMS:
            raise ValueError(
                f"unknown EMBEDDING_MODEL={self.embedding_model}; add its dimension to "
                f"config.EMBEDDING_DIMS (known: {sorted(EMBEDDING_DIMS)})"
            )
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def embedding_dim(self) -> int:
        """Vector size of EMBEDDING_MODEL; recorded in results files with the rest of the config."""
        return EMBEDDING_DIMS[self.embedding_model]

    def openai_client_options(self) -> dict[str, Any]:
        """Key, per-attempt timeout, retry bound and HTTP client shared by every OpenAI chat and
        embedding client. The HTTP client holds each call to the request's deadline, if one is
        set (stockdesk.deadline), so a request the service gave up on (504) stops."""
        from stockdesk.deadline import deadline_http_client

        return {
            "api_key": self.openai_api_key,
            "timeout": self.api_request_timeout_s,
            "max_retries": OPENAI_MAX_RETRIES,
            "http_client": deadline_http_client(self.api_request_timeout_s),
        }

    def experiment_config(self) -> dict[str, object]:
        """The settings that define an experiment, safe to write into results files."""
        return self.model_dump(exclude=SERVICE_SETTINGS)


# Infrastructure, secrets and service settings: left out of results files' config.
SERVICE_SETTINGS = {
    "database_url",
    "openai_api_key",
    "log_level",
    "api_request_timeout_s",
    "eval_concurrency",
    "cli_call_deadline_s",
    "phoenix_url",
    "edgar_identity",
    "alpha_vantage_api_key",
    "market_cache_ttl_s",
    "edgar_data_dir",
    "tracing",
    "otel_exporter_otlp_endpoint",
    "trace_content",
    "phoenix_project_name",
}


@cache
def get_settings() -> Settings:
    """Return the settings, loaded once per process."""
    return Settings()
