"""Tests for settings validation. No .env: values are passed in."""

import pytest
from pydantic import ValidationError

from stockdesk.config import Settings


def settings(**values) -> Settings:
    return Settings(_env_file=None, **values)


def test_large_embedding_model_needs_3072_dimensions():
    assert (
        settings(embedding_model="text-embedding-3-large", embedding_dim=3072).embedding_dim == 3072
    )
    with pytest.raises(ValidationError, match="produces 3072-dimensional vectors"):
        settings(embedding_model="text-embedding-3-large", embedding_dim=1536)
    with pytest.raises(ValidationError, match="produces 1536-dimensional vectors"):
        settings(embedding_model="text-embedding-3-small")  # default EMBEDDING_DIM is 3072


def test_defaults_are_experiment_012():
    config = settings().experiment_config()

    assert {k: config[k] for k in DEFAULTS_012} == DEFAULTS_012


DEFAULTS_012 = {
    "table": "naive_1000_large",
    "embedding_model": "text-embedding-3-large",
    "embedding_dim": 3072,
    "chunk_size": 1000,
    "chunk_overlap": 200,
    "retriever": "expand",
    "retrieval_k": 10,
    "max_pages": 5,
    "exclude_exhibits": True,
    "answer_prompt": "v2",
}


def test_answer_prompt_defaults_to_v2_and_is_in_the_experiment_config():
    assert settings().answer_prompt == "v2"
    assert settings(answer_prompt="v1").experiment_config()["answer_prompt"] == "v1"


def test_rejected_experiments_leave_no_settings():
    config = settings().experiment_config()

    for removed in ("chunking", "query_rewrite", "hybrid", "agent_prefetch", "agent_tools"):
        assert removed not in config


def test_openai_clients_are_bounded_by_the_request_timeout():
    options = settings(api_request_timeout_s=12.5).openai_client_options()

    assert options["timeout"] == 12.5
    assert options["max_retries"] == 1
