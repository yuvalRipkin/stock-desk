"""List-price cost of LLM calls, shared by the eval runner and the HTTP service."""

# List price in USD per 1M tokens of each answering model: input, cached input, output. These
# reproduce the costs in the README (016: ~$0.0127 per question). Check them against the
# provider's price page before adding a model or trusting a new run's cost.
PRICES_PER_1M = {
    "gpt-5.4-mini": {"input": 0.75, "cached_input": 0.075, "output": 4.50},
    # the judge; from price aggregators (2026-12), not checked on OpenAI's own page
    "gpt-5.4": {"input": 2.50, "cached_input": 0.25, "output": 15.00},
}


def cost_usd(
    model: str | None,
    input_tokens: int | None,
    output_tokens: int | None,
    cache_read_tokens: int | None = None,
) -> float | None:
    """List-price cost of a question's LLM calls; None for an unpriced model or missing tokens.

    input_tokens includes cache_read_tokens, which are billed at the cached-input price.
    """
    prices = PRICES_PER_1M.get(model or "")
    if prices is None or input_tokens is None or output_tokens is None:
        return None
    cached = cache_read_tokens or 0
    return (
        (input_tokens - cached) * prices["input"]
        + cached * prices["cached_input"]
        + output_tokens * prices["output"]
    ) / 1e6


def cost_parts(
    model: str | None,
    input_tokens: int | None,
    output_tokens: int | None,
    cache_read_tokens: int | None = None,
) -> tuple[float, float] | None:
    """cost_usd split into (input incl. cached input, output); None when cost_usd is None."""
    total = cost_usd(model, input_tokens, output_tokens, cache_read_tokens)
    if total is None or output_tokens is None:
        return None
    output = output_tokens * PRICES_PER_1M[model or ""]["output"] / 1e6
    return total - output, output
