"""Market data (stockdesk.market) on recorded responses in tests/fixtures/market: the yfinance
history of NVDA and an Alpha Vantage MCP TIME_SERIES_DAILY reply. No network."""

import json
import math
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from stockdesk import market
from stockdesk.agent import graph
from stockdesk.api import display
from stockdesk.market import History, MarketDataError

FIXTURES = Path(__file__).parent / "fixtures" / "market"
YF = json.loads((FIXTURES / "nvda_daily_yf.json").read_text())
AV_TEXT = (FIXTURES / "nvda_daily_av_mcp.txt").read_text()
TODAY = date(2026, 12, 4)  # the recordings end here


def yf_closes() -> pd.Series:
    return pd.Series({date.fromisoformat(d): c for d, c, _ in YF["rows"]}).sort_index()


@pytest.fixture
def backend(monkeypatch):
    """The yfinance backend replaced by the recording; returns the list of requests made."""
    requests: list[tuple[str, date, date]] = []

    def fake(ticker, start, end):
        requests.append((ticker, start, end))
        if ticker.upper() != "NVDA":
            raise MarketDataError(f"no prices for {ticker!r} from yfinance")
        closes = yf_closes()
        return History(
            "NVDA", "yfinance", closes[(closes.index >= start) & (closes.index <= end)], True
        )

    settings = market.get_settings().model_copy(
        update={"market_data": "yfinance", "market_cache_ttl_s": 900.0}
    )
    monkeypatch.setattr(market, "get_settings", lambda: settings)
    monkeypatch.setitem(market.BACKENDS, "yfinance", fake)
    market.clear_cache()
    yield requests
    market.clear_cache()


# --- Alpha Vantage replies ----------------------------------------------------------------------


def test_parse_alphavantage_recorded_reply():
    closes = market.parse_alphavantage(AV_TEXT, "NVDA")
    assert len(closes) == 100  # the free key's compact output
    assert closes.index[-1] == date(2026, 12, 4) and closes.iloc[-1] == pytest.approx(138.81)
    assert closes.index.is_monotonic_increasing


@pytest.mark.parametrize(
    "body",
    [
        {"error": {"type": "rate_limit", "message": "outputsize=full is a premium feature"}},
        {"Note": "Thank you for using Alpha Vantage! Our standard API rate limit is 25 per day."},
        {"Information": "The **demo** API key is for demo purposes only."},
        {"Error Message": "Invalid API call."},
        {"Meta Data": {}},
    ],
)
def test_alphavantage_errors_arrive_as_200_bodies(body):
    with pytest.raises(MarketDataError):
        market.parse_alphavantage(json.dumps(body), "NVDA")


def test_alphavantage_needs_a_key(monkeypatch):
    settings = market.get_settings().model_copy(update={"alpha_vantage_api_key": None})
    monkeypatch.setattr(market, "get_settings", lambda: settings)
    with pytest.raises(MarketDataError, match="ALPHA_VANTAGE_API_KEY"):
        market.alphavantage_history("NVDA", date(2026, 9, 1), TODAY)


def test_alphavantage_transport_errors_never_show_the_url(monkeypatch):
    from pydantic import SecretStr

    settings = market.get_settings().model_copy(
        update={"alpha_vantage_api_key": SecretStr("secret-key-123")}
    )
    monkeypatch.setattr(market, "get_settings", lambda: settings)
    with pytest.raises(MarketDataError) as info:  # the network is blocked in unit tests
        market.alphavantage_history("NVDA", date(2026, 9, 1), TODAY)
    assert "secret-key-123" not in str(info.value) and info.value.__cause__ is None


# --- indicators, checked against the formulas -------------------------------------------------


def wilder_rsi(closes: pd.Series, n: int = 14) -> float:
    delta = closes.diff().dropna().tolist()
    gains = [max(d, 0.0) for d in delta]
    losses = [max(-d, 0.0) for d in delta]
    avg_gain, avg_loss = sum(gains[:n]) / n, sum(losses[:n]) / n
    for g, loss in zip(gains[n:], losses[n:], strict=True):
        avg_gain = (avg_gain * (n - 1) + g) / n
        avg_loss = (avg_loss * (n - 1) + loss) / n
    return 100 - 100 / (1 + avg_gain / avg_loss)


def test_indicators_match_their_definitions():
    closes = yf_closes()
    values = market.indicators(closes)
    assert values["sma_20"] == pytest.approx(closes.tail(20).mean())
    assert values["sma_200"] == pytest.approx(closes.tail(200).mean())
    assert values["rsi_14"] == pytest.approx(wilder_rsi(closes), abs=0.01)
    log_returns = [
        math.log(b / a) for a, b in zip(closes.tolist()[-31:-1], closes.tolist()[-30:], strict=True)
    ]
    mean = sum(log_returns) / 30
    std = math.sqrt(sum((r - mean) ** 2 for r in log_returns) / 29)
    assert values["volatility_30d"] == pytest.approx(std * math.sqrt(252) * 100)
    assert values["return_3mo"] == pytest.approx((closes.iloc[-1] / closes.iloc[-64] - 1) * 100)


def test_short_history_has_no_long_indicators():
    values = market.indicators(market.parse_alphavantage(AV_TEXT, "NVDA"))  # 100 days
    assert values["sma_200"] is None and values["sma_50"] is not None


# --- the tools ------------------------------------------------------------------------------------


def test_price_history_reply(backend):
    reply = market.price_history("NVDA", "3mo", None, None, today=TODAY)
    assert reply.startswith("NVDA daily closes 2026-09-")
    assert "last close 138.81 on 2026-12-04" in reply and "market data: yfinance" in reply
    assert "month-end closes:" in reply and "2026-11:" in reply
    closes = yf_closes()
    window = closes[closes.index >= date(2026, 9, 3)]
    assert f"change {(window.iloc[-1] / window.iloc[0] - 1) * 100:+.2f}%" in reply


def test_explicit_dates_and_bad_windows(backend):
    reply = market.price_history("NVDA", None, "2026-01-02", "2026-03-31", today=TODAY)
    assert "2026-01-02 to 2026-03-31" in reply
    with pytest.raises(MarketDataError, match="period"):
        market.price_history("NVDA", "5d", None, None, today=TODAY)
    with pytest.raises(MarketDataError, match="YYYY-MM-DD"):
        market.price_history("NVDA", None, "Jan 2", None, today=TODAY)


def test_indicators_reply(backend):
    reply = market.technical_indicators(
        "NVDA", ["rsi_14", "sma_50", "return_3mo"], None, today=TODAY
    )
    assert reply.startswith("NVDA as of 2026-12-04 (last close 138.81")
    assert "rsi_14: " in reply and "return_3mo (last 63 trading days): " in reply
    with pytest.raises(MarketDataError, match="indicators"):
        market.technical_indicators("NVDA", ["macd"], None, today=TODAY)


def test_repeat_requests_are_served_from_the_cache(backend, monkeypatch):
    market.price_history("NVDA", "3mo", None, None, today=TODAY)
    market.price_history("NVDA", "3mo", None, None, today=TODAY)
    assert len(backend) == 1
    settings = market.get_settings().model_copy(update={"market_cache_ttl_s": 0.0})
    monkeypatch.setattr(market, "get_settings", lambda: settings)
    market.price_history("NVDA", "3mo", None, None, today=TODAY)
    assert len(backend) == 2  # a TTL of 0 turns the cache off


def test_agent_market_tools_reply_with_errors_and_stay_out_of_the_given_setting(backend):
    call = {
        "name": "get_price_history",
        "args": {"ticker": "ZZZZ", "period": "3mo", "start": None, "end": None},
    }
    reply, record, _, _ = graph.run_tool(call, None, open_setting=True)
    assert reply == "Error: no prices for 'ZZZZ' from yfinance" and record.result == reply
    bad = {
        "name": "get_technical_indicators",
        "args": {"ticker": "NVDA", "indicators": "rsi", "as_of": None},
    }
    assert (
        graph.run_tool(bad, None, open_setting=True)[0]
        == "Error: indicators must be a list of names."
    )
    given, _, _, _ = graph.run_tool(call, "DOC", open_setting=False)
    assert given.startswith("Error: unknown tool 'get_price_history'")


def test_market_figures_are_credited_to_market_data():
    call = graph.ToolCall(
        "get_technical_indicators",
        {"ticker": "NVDA", "indicators": ["rsi_14"]},
        [],
        result="NVDA as of 2026-12-04 (last close 138.81; market data: yfinance):\nrsi_14: 34.63",
    )
    result = graph.AgentResult(
        answer="RSI is 34.63 at a close of $138.81.",
        docs=[],
        queries=[],
        tool_calls=[call],
        steps=1,
        llm_calls=2,
        input_tokens=1,
        output_tokens=1,
        cache_read_tokens=0,
        llm_usage=[],
        context_chars=0,
        timing={},
    )
    assert {(s.figure, s.source) for s in display.sources("q", result)} == {
        ("34.63", "market_data"),
        ("$138.81", "market_data"),
    }


def test_one_request_serves_every_window_and_indicator_of_a_ticker(backend):
    market.price_history("NVDA", "3mo", None, None, today=TODAY)
    market.technical_indicators("NVDA", ["rsi_14", "sma_200"], None, today=TODAY)
    market.price_history("NVDA", "1mo", None, None, today=TODAY)
    assert len(backend) == 1
    market.price_history("NVDA", "2y", None, None, today=TODAY)  # reaches past the lookback
    assert len(backend) == 2
