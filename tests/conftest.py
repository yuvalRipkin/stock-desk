"""Test safety: unit tests cannot reach the network, so nothing calls OpenAI (or anything else)
by accident.

- Every inet socket connect and DNS lookup raises NetworkBlocked. Tests marked `integration`
  may reach loopback only (the CI Postgres service).
- OPENAI_API_KEY is replaced with a dummy before any settings are read (environment variables
  beat .env), so even a call that got through could not authenticate. EDGAR_IDENTITY and
  ALPHA_VANTAGE_API_KEY are blanked, so live EDGAR and market data are off.
- TRACING=off: the service never installs an exporter in tests.
"""

import os
import socket

import pytest

os.environ["OPENAI_API_KEY"] = "sk-test-network-blocked"
# live data sources off unless a test turns them on with fakes (environment beats .env)
os.environ["EDGAR_IDENTITY"] = ""
os.environ["ALPHA_VANTAGE_API_KEY"] = ""
os.environ["TRACING"] = "off"

LOOPBACK = {"localhost", "127.0.0.1", "::1"}
_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_getaddrinfo = socket.getaddrinfo


class NetworkBlocked(RuntimeError):
    """A unit test tried to use the network."""


def _host(address) -> str | None:
    return address[0] if isinstance(address, tuple) and address else None


@pytest.fixture(autouse=True)
def block_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    allow_loopback = request.node.get_closest_marker("integration") is not None

    def allowed(host: str | None) -> bool:
        return allow_loopback and host in LOOPBACK

    def guard(sock: socket.socket, address) -> None:
        if sock.family in (socket.AF_INET, socket.AF_INET6) and not allowed(_host(address)):
            raise NetworkBlocked(f"network access in a unit test: connect to {address!r}")

    def connect(self, address):
        guard(self, address)
        return _real_connect(self, address)

    def connect_ex(self, address):
        guard(self, address)
        return _real_connect_ex(self, address)

    def getaddrinfo(host, *args, **kwargs):
        if not allowed(host if isinstance(host, str) else None):
            raise NetworkBlocked(f"network access in a unit test: DNS lookup of {host!r}")
        return _real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


from edgar_fakes import edgar  # noqa: E402, F401 - the recorded-EDGAR fixture, for every test
