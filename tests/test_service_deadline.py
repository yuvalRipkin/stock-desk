"""The service's total deadline (stockdesk.deadline): every OpenAI call /ask makes is held to it,
and a request past it ends its work. The OpenAI SDK is real; its network layer is a stalling
fake, so nothing leaves the machine."""

import threading
import time

import httpx2
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from stockdesk import deadline, rag, store
from stockdesk.api import app as api
from stockdesk.deadline import DeadlineTransport, check, remaining, request_deadline


class StallTransport(httpx2.BaseTransport):
    """A server that never answers: each request blocks until its read timeout, then fails
    the way httpx does. Records the read timeout each request was given."""

    def __init__(self) -> None:
        self.read_timeouts: list[float | None] = []

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        read = (request.extensions.get("timeout") or {}).get("read")
        self.read_timeouts.append(read)
        time.sleep(min(read or 30.0, 30.0))
        raise httpx2.ReadTimeout("stalled", request=request)


class TrickleStream(httpx2.SyncByteStream):
    def __iter__(self):
        while True:  # a byte every 50 ms, forever: no per-read timeout ever fires
            time.sleep(0.05)
            yield b" "


class TrickleTransport(httpx2.BaseTransport):
    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, stream=TrickleStream(), request=request)


def request() -> httpx2.Request:
    r = httpx2.Request("POST", "https://api.openai.test/v1/chat/completions")
    r.extensions["timeout"] = {"connect": 60.0, "read": 60.0, "write": 60.0, "pool": 60.0}
    return r


# --- the transport ------------------------------------------------------------------------------


def test_outside_a_deadline_nothing_changes():
    inner = StallTransport()
    inner.handle_request = lambda r: httpx2.Response(200, request=r)  # type: ignore[method-assign]
    assert remaining() is None
    check()  # no deadline: never raises
    assert DeadlineTransport(inner).handle_request(request()).status_code == 200


def test_in_flight_timeouts_are_cut_to_the_time_left():
    inner = StallTransport()
    start = time.monotonic()
    with request_deadline(0.3), pytest.raises(httpx2.ReadTimeout):
        DeadlineTransport(inner).handle_request(request())
    assert inner.read_timeouts[0] is not None and inner.read_timeouts[0] <= 0.3
    assert time.monotonic() - start < 1.0


def test_no_call_starts_after_the_deadline():
    inner = StallTransport()
    with request_deadline(0.0):
        with pytest.raises(httpx2.ConnectTimeout):
            DeadlineTransport(inner).handle_request(request())
        with pytest.raises(deadline.DeadlineExceeded):
            check("a tool call")
    assert inner.read_timeouts == []  # never sent


def test_a_trickling_response_is_cut_off_at_the_deadline():
    start = time.monotonic()
    with request_deadline(0.3):
        response = DeadlineTransport(TrickleTransport()).handle_request(request())
        with pytest.raises(httpx2.ReadTimeout):
            for _ in response.stream:
                pass
    assert time.monotonic() - start < 1.0


# --- /ask, end to end ---------------------------------------------------------------------------


@pytest.fixture
def stalled(monkeypatch):
    """The OpenAI clients' network replaced by StallTransport; returns it."""
    transport = StallTransport()
    monkeypatch.setattr(deadline, "_inner_transport", lambda: transport)
    deadline.deadline_http_client.cache_clear()
    yield transport
    deadline.deadline_http_client.cache_clear()


def test_ask_past_its_deadline_is_504_and_its_work_ends(stalled, monkeypatch):
    settings = api.get_settings().model_copy(
        update={"llm_model": "gpt-5.4-mini", "answer_mode": "rag", "api_request_timeout_s": 0.5}
    )
    for module in (api, rag):
        monkeypatch.setattr(module, "get_settings", lambda: settings)
    monkeypatch.setattr(api, "warm_store", lambda: None)
    monkeypatch.setattr(api, "read_exhibit_cutoff", lambda doc: None)
    page = Document(page_content="Net revenue 23,601", metadata={"doc_name": "AMD", "page": 47})
    monkeypatch.setattr(rag, "get_retriever", lambda name: lambda q, d, k: [page])
    ended = threading.Event()
    real = api._answer_question

    def tracked(*args, **kwargs):
        try:
            return real(*args, **kwargs)
        finally:
            ended.set()  # the worker thread is done with the request

    monkeypatch.setattr(api, "_answer_question", tracked)
    with TestClient(api.create_app(observability=False), raise_server_exceptions=False) as c:
        start = time.monotonic()
        response = c.post("/ask", json={"question": "Revenue?", "doc_name": "AMD_2022_10K"})
        elapsed = time.monotonic() - start

    assert response.status_code == 504, response.text
    assert response.json()["error"]["code"] == "timeout"
    assert elapsed < 3.0  # the deadline (0.5 s), not the client's 60 s timeout or the backstop
    assert ended.wait(1.0)  # no thread left running
    # one call was sent, with its read timeout cut to the deadline; the SDK's retry was refused
    assert len(stalled.read_timeouts) == 1 and stalled.read_timeouts[0] <= 0.5


def test_embedding_calls_keep_to_the_deadline_too(stalled, monkeypatch):
    settings = store.get_settings().model_copy(update={"api_request_timeout_s": 60.0})
    monkeypatch.setattr(store, "get_settings", lambda: settings)
    embeddings = store.embedding_service()
    # embed_query tokenizes first, and tiktoken downloads its encoding over the network, which
    # conftest blocks: with the length check on, the call failed before reaching the transport
    embeddings.check_embedding_ctx_length = False
    start = time.monotonic()
    with request_deadline(0.3), pytest.raises(Exception):  # noqa: B017 - the SDK's timeout error
        embeddings.embed_query("revenue")
    assert time.monotonic() - start < 2.0 and stalled.read_timeouts[0] <= 0.3
