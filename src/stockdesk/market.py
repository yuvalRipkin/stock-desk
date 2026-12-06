"""Market data for the open-setting agent: price history and a few indicators.

Two backends behind one interface (MARKET_DATA):
- yfinance (default): daily history from Yahoo Finance, split- and dividend-adjusted; no key.
  Unofficial (it scrapes Yahoo), so it can break or be throttled.
- alphavantage: the Alpha Vantage MCP server (mcp.alphavantage.co) through
  langchain-mcp-adapters, with ALPHA_VANTAGE_API_KEY. The free key allows 25 requests a day
  (5 a minute), and only the last 100 trading days of unadjusted daily prices (outputsize=full
  and adjusted series are premium), so it is opt-in. Only TIME_SERIES_DAILY is called.

Either way, indicators are computed here with pandas-ta from the daily closes, so one request
per ticker serves every indicator: the return over the last 63 trading days, simple moving
averages (20, 50, 200 days), RSI (14 days) and annualized volatility of daily log returns (30
days). Responses are
cached in process for MARKET_CACHE_TTL_S seconds, so a repeated question costs no request.
"""

import asyncio
import json
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from stockdesk import observability as obs
from stockdesk.answering import AnswerError
from stockdesk.config import get_settings

PERIODS = {"1mo": 31, "3mo": 92, "6mo": 183, "1y": 366, "2y": 731}
INDICATORS = ("return_3mo", "sma_20", "sma_50", "sma_200", "rsi_14", "volatility_30d")
TRADING_DAYS_3MO = 63
LOOKBACK_DAYS = 300  # calendar days of history fetched for indicators (enough for SMA 200)
AV_URL = "https://mcp.alphavantage.co/mcp"


class MarketDataError(AnswerError):
    """No data: unknown ticker, a rate limit, a premium-only request, or no key."""


@dataclass(frozen=True)
class History:
    ticker: str
    source: str  # "yfinance" or "alphavantage"
    closes: pd.Series  # daily closes indexed by date, ascending
    adjusted: bool  # split- and dividend-adjusted closes


# --- backends -----------------------------------------------------------------------------------


def yfinance_history(ticker: str, start: date, end: date) -> History:
    import yfinance as yf

    try:
        frame = yf.Ticker(ticker).history(
            start=start.isoformat(),
            end=(end + timedelta(days=1)).isoformat(),
            interval="1d",
            auto_adjust=True,
        )
    except Exception as e:  # noqa: BLE001 - yfinance raises many types
        raise MarketDataError(f"yfinance failed for {ticker}: {e}") from e
    if frame is None or frame.empty:
        raise MarketDataError(f"no prices for {ticker!r} from yfinance")
    closes = pd.Series(frame["Close"].to_numpy(dtype=float), index=[i.date() for i in frame.index])
    return History(ticker.upper(), "yfinance", closes, adjusted=True)


def parse_alphavantage(text: str, ticker: str) -> pd.Series:
    """Daily closes from a TIME_SERIES_DAILY reply (JSON); MarketDataError on an error reply."""
    try:
        body = json.loads(text)
    except json.JSONDecodeError as e:
        raise MarketDataError(f"unreadable Alpha Vantage reply for {ticker}") from e
    if not isinstance(body, dict):
        raise MarketDataError(f"unexpected Alpha Vantage reply for {ticker}")
    for key in ("error", "Note", "Information", "Error Message"):
        if key in body:  # rate limits and premium-only requests come back as HTTP 200 bodies
            detail = body[key]
            message = detail.get("message") if isinstance(detail, dict) else detail
            raise MarketDataError(f"Alpha Vantage: {str(message)[:200]}")
    series = body.get("Time Series (Daily)")
    if not isinstance(series, dict) or not series:
        raise MarketDataError(f"no daily prices for {ticker!r} from Alpha Vantage")
    closes = {date.fromisoformat(d): float(v["4. close"]) for d, v in series.items()}
    return pd.Series(closes).sort_index()


def alphavantage_history(ticker: str, start: date, end: date) -> History:
    key = get_settings().alpha_vantage_api_key
    if key is None or not key.get_secret_value():
        raise MarketDataError("ALPHA_VANTAGE_API_KEY is not set")
    from langchain_mcp_adapters.client import MultiServerMCPClient

    async def call() -> str:
        url = f"{AV_URL}?apikey={key.get_secret_value()}"
        client = MultiServerMCPClient(
            {"alphavantage": {"transport": "streamable_http", "url": url}}
        )
        tools = {t.name: t for t in await client.get_tools()}
        out = await tools["TIME_SERIES_DAILY"].ainvoke(
            {"symbol": ticker, "outputsize": "compact", "datatype": "json"}
        )
        if isinstance(out, list):
            return "".join(part.get("text", "") for part in out if isinstance(part, dict))
        return str(out)

    try:
        text = asyncio.run(call())  # the agent is synchronous; each call runs its own loop
    except MarketDataError:
        raise
    except Exception as e:  # noqa: BLE001 - transport errors: never echo the URL (it has the key)
        raise MarketDataError(f"Alpha Vantage MCP call failed: {type(e).__name__}") from None
    closes = parse_alphavantage(text, ticker)
    return History(ticker.upper(), "alphavantage", closes[closes.index >= start], adjusted=False)


BACKENDS: dict[str, Callable[[str, date, date], History]] = {
    "yfinance": yfinance_history,
    "alphavantage": alphavantage_history,
}


# --- cache --------------------------------------------------------------------------------------

# one entry per (backend, ticker, end date), covering at least LOOKBACK_DAYS before it: any
# window inside is served from it, so a question costs one request per ticker
_cache: dict[tuple[str, str, date], tuple[float, date, History]] = {}
_lock = threading.Lock()


def history(ticker: str, start: date, end: date) -> History:
    """Daily closes covering start to end from the configured backend, cached for the TTL. The
    request covers at least LOOKBACK_DAYS, so later windows and indicators reuse it (Alpha
    Vantage's free tier returns its last 100 days whatever the window)."""
    settings = get_settings()
    backend = settings.market_data
    key = (backend, ticker.upper(), end)
    first = min(start, end - timedelta(days=LOOKBACK_DAYS))
    now = time.monotonic()
    with _lock:
        hit = _cache.get(key)
        if hit is not None and now - hit[0] < settings.market_cache_ttl_s and hit[1] <= start:
            return hit[2]
    with obs.span(obs.MARKET_SPAN, backend=backend, ticker=ticker.upper()) as s:
        s.set_attribute("tool.name", f"market.{backend}")
        result = BACKENDS[backend](ticker, first, end)
        obs.set_attributes(s, points=len(result.closes), cache_hit=False)
    with _lock:
        _cache[key] = (now, first, result)
    return result


def clear_cache() -> None:
    with _lock:
        _cache.clear()


# --- indicators (pure) --------------------------------------------------------------------------


def indicators(closes: pd.Series) -> dict[str, float | None]:
    """The latest value of each indicator over these daily closes (None without enough data)."""
    import pandas_ta as ta

    def last(series: pd.Series | None) -> float | None:
        if series is None or series.dropna().empty:
            return None
        return float(series.dropna().iloc[-1])

    log_returns = (closes / closes.shift(1)).apply(math.log)
    vol = log_returns.rolling(30).std() * math.sqrt(252) * 100 if len(closes) > 30 else None
    recent = closes.tail(TRADING_DAYS_3MO + 1)
    return {
        "return_3mo": (
            float(recent.iloc[-1] / recent.iloc[0] - 1) * 100
            if len(closes) > TRADING_DAYS_3MO
            else None
        ),
        "sma_20": last(ta.sma(closes, length=20)) if len(closes) >= 20 else None,
        "sma_50": last(ta.sma(closes, length=50)) if len(closes) >= 50 else None,
        "sma_200": last(ta.sma(closes, length=200)) if len(closes) >= 200 else None,
        "rsi_14": last(ta.rsi(closes, length=14)) if len(closes) > 14 else None,
        "volatility_30d": last(vol),
    }


def window(
    period: str | None, start: str | None, end: str | None, today: date
) -> tuple[date, date]:
    """The dates a tool call asks for: start/end (YYYY-MM-DD), or a period ending today."""
    try:
        stop = date.fromisoformat(end) if end else today
        if start:
            return date.fromisoformat(start), stop
    except ValueError as e:
        raise MarketDataError("dates must be YYYY-MM-DD") from e
    days = PERIODS.get(period or "3mo")
    if days is None:
        raise MarketDataError(f"period must be one of {', '.join(PERIODS)}")
    return stop - timedelta(days=days), stop


# --- the agent's tools ----------------------------------------------------------------------------


def _source(h: History) -> str:
    kind = "adjusted" if h.adjusted else "unadjusted"
    return f"market data: {h.source}, daily {kind} closes"


def price_history(
    ticker: str, period: str | None, start: str | None, end: str | None, today: date | None = None
) -> str:
    """get_price_history's reply: the window's first and last close, return, high and low, and
    month-end closes (a compact series, not every day)."""
    first_day, last_day = window(period, start, end, today or date.today())
    h = history(ticker, first_day, last_day)
    closes = h.closes[(h.closes.index >= first_day) & (h.closes.index <= last_day)]
    if len(closes) < 2:
        raise MarketDataError(
            f"fewer than 2 prices for {ticker} between {first_day} and {last_day}"
        )
    covered = f"{closes.index[0]} to {closes.index[-1]}"
    if closes.index[0] > first_day + timedelta(days=7):  # the free Alpha Vantage key: 100 days
        covered += f" (data starts {closes.index[0]}; earlier prices unavailable)"
    change = (closes.iloc[-1] / closes.iloc[0] - 1) * 100
    monthly = closes.groupby([f"{d.year}-{d.month:02d}" for d in closes.index]).last()
    month_lines = ", ".join(f"{month}: {v:.2f}" for month, v in monthly.items())
    return (
        f"{h.ticker} daily closes {covered} ({len(closes)} trading days; {_source(h)}):\n"
        f"first close {closes.iloc[0]:.2f} on {closes.index[0]}, last close {closes.iloc[-1]:.2f} "
        f"on {closes.index[-1]}, change {change:+.2f}%\n"
        f"high {closes.max():.2f} on {closes.idxmax()}, "
        f"low {closes.min():.2f} on {closes.idxmin()}\n"
        f"month-end closes: {month_lines}"
    )


def technical_indicators(
    ticker: str, names: list[str], as_of: str | None, today: date | None = None
) -> str:
    """get_technical_indicators' reply: each indicator's value as of the last trading day on or
    before as_of (default: the latest)."""
    unknown = [n for n in names if n not in INDICATORS]
    if unknown or not names:
        raise MarketDataError(f"indicators must be some of {', '.join(INDICATORS)}")
    try:
        last_day = date.fromisoformat(as_of) if as_of else (today or date.today())
    except ValueError as e:
        raise MarketDataError("as_of must be YYYY-MM-DD") from e
    h = history(ticker, last_day - timedelta(days=LOOKBACK_DAYS), last_day)
    closes = h.closes[h.closes.index <= last_day]
    if closes.empty:
        raise MarketDataError(f"no prices for {ticker} on or before {last_day}")
    values = indicators(closes)
    shown = []
    for name in names:
        v = values[name]
        if v is None:
            shown.append(f"{name}: not enough history ({len(closes)} days from {h.source})")
        elif name == "return_3mo":
            shown.append(f"{name} (last {TRADING_DAYS_3MO} trading days): {v:+.2f}%")
        elif name == "volatility_30d":
            shown.append(f"{name} (annualized, daily log returns): {v:.2f}%")
        else:
            shown.append(f"{name}: {v:.2f}")
    return (
        f"{h.ticker} as of {closes.index[-1]} (last close {closes.iloc[-1]:.2f}; {_source(h)}):\n"
        + "\n".join(shown)
    )
