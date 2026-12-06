"""Total wall-clock deadlines: for a blocking call (CLIs), and for a service request.

The OpenAI client's timeout is per network read (httpx): a connection that keeps sending bytes,
or one stuck where the read timeout does not apply, can hold a call far past it, and a long CLI
run (an eval, a re-judge, a smoke set) then hangs with no error. call_with_deadline runs the
call in a daemon thread and gives up after `seconds`: the caller gets DeadlineExceeded, records
it, and moves on; the abandoned thread cannot keep the process from exiting.

In the service, a thread cannot be killed, so /ask's work is held to its deadline from inside:
request_deadline() sets it for the request, DeadlineTransport (on every OpenAI client) refuses
calls after it and cuts the timeouts of a call in flight to the time left, and the agent checks
it before each tool call. A request past its deadline fails its current call and starts no new
one, so its worker thread ends instead of running on.
"""

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from typing import Any

import httpx2


class DeadlineExceeded(TimeoutError):
    """The call did not finish within its deadline."""


def call_with_deadline[T](fn: Callable[[], T], seconds: float, what: str = "call") -> T:
    """fn(), or DeadlineExceeded after `seconds`. fn's own exception is re-raised."""
    outcome: dict[str, Any] = {}
    done = threading.Event()

    def run() -> None:
        try:
            outcome["value"] = fn()
        except BaseException as e:  # noqa: BLE001 - handed back to the caller below
            outcome["error"] = e
        finally:
            done.set()

    threading.Thread(target=run, name=f"deadline:{what}", daemon=True).start()
    if not done.wait(seconds):
        raise DeadlineExceeded(f"{what} did not finish within {seconds:g} s")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]  # type: ignore[no-any-return]


# --- a request's deadline, for every OpenAI call made on its behalf (the service) ---------------

_deadline: ContextVar[float | None] = ContextVar("stockdesk_deadline", default=None)


@contextmanager
def request_deadline(seconds: float) -> Iterator[None]:
    """Everything run in this context (and threads that copy it, such as the agent's tool
    threads) must finish within `seconds`: see DeadlineTransport and check()."""
    token = _deadline.set(time.monotonic() + seconds)
    try:
        yield
    finally:
        _deadline.reset(token)


def remaining() -> float | None:
    """Seconds left before the current deadline, or None outside one."""
    end = _deadline.get()
    return None if end is None else end - time.monotonic()


def check(what: str = "work") -> None:
    """Raise DeadlineExceeded if the current deadline has passed (before starting `what`)."""
    left = remaining()
    if left is not None and left <= 0:
        raise DeadlineExceeded(f"deadline passed before {what}")


class _DeadlineStream(httpx2.SyncByteStream):
    """A response body that stops at the deadline, even if the server keeps sending."""

    def __init__(self, inner: httpx2.SyncByteStream, request: httpx2.Request):
        self.inner, self.request = inner, request

    def __iter__(self) -> Iterator[bytes]:
        for chunk in self.inner:
            left = remaining()
            if left is not None and left <= 0:
                raise httpx2.ReadTimeout("request deadline passed", request=self.request)
            yield chunk

    def close(self) -> None:
        self.inner.close()


class DeadlineTransport(httpx2.BaseTransport):
    """Holds every request to the current deadline: one past it is not sent, and the connect,
    read, write and pool timeouts of one in flight are cut to the time left, so a stalled call
    fails at the deadline (as a timeout, which the OpenAI SDK turns into APITimeoutError).
    Outside a deadline it changes nothing."""

    def __init__(self, inner: httpx2.BaseTransport):
        self.inner = inner

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        left = remaining()
        if left is None:
            return self.inner.handle_request(request)
        if left <= 0:
            raise httpx2.ConnectTimeout("request deadline passed", request=request)
        timeouts = dict(request.extensions.get("timeout") or {})
        request.extensions["timeout"] = {
            k: left if v is None else min(v, left)
            for k, v in (timeouts or dict.fromkeys(("connect", "read", "write", "pool"))).items()
        }
        response = self.inner.handle_request(request)
        stream = response.stream
        if isinstance(stream, httpx2.SyncByteStream):
            response.stream = _DeadlineStream(stream, request)
        return response

    def close(self) -> None:
        self.inner.close()


def _inner_transport() -> httpx2.BaseTransport:
    return httpx2.HTTPTransport()  # tests replace it with a stalling fake


@cache  # one connection pool per timeout, shared by every client and thread
def deadline_http_client(timeout: float) -> httpx2.Client:
    """An HTTP client for the OpenAI SDK (chat and embeddings) that keeps to the deadline,
    with the SDK's own defaults otherwise."""
    from openai import DefaultHttpxClient

    return DefaultHttpxClient(transport=DeadlineTransport(_inner_transport()), timeout=timeout)
