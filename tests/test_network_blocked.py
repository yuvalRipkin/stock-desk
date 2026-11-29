"""The conftest guard: unit tests cannot reach the network."""

import socket

import httpx
import openai
import pytest
from conftest import NetworkBlocked

from stockdesk.config import Settings


def test_socket_connect_is_blocked():
    with pytest.raises(NetworkBlocked):
        socket.create_connection(("93.184.216.34", 443), timeout=1)


def test_loopback_is_blocked_too_in_unit_tests():
    with pytest.raises(NetworkBlocked):
        socket.create_connection(("127.0.0.1", 5432), timeout=1)


def test_dns_is_blocked():
    with pytest.raises(NetworkBlocked):
        socket.getaddrinfo("api.openai.com", 443)


def test_http_clients_cannot_connect():
    # not an OSError, so no client retries it or turns it into a "connection error"
    with pytest.raises(NetworkBlocked):
        httpx.get("https://api.openai.com/v1/models", timeout=1)


def test_openai_client_cannot_connect():
    client = openai.OpenAI(max_retries=2, timeout=1)
    with pytest.raises(NetworkBlocked):
        client.models.list()


def test_settings_get_a_dummy_api_key():
    assert Settings().openai_api_key.get_secret_value() == "sk-test-network-blocked"


@pytest.mark.integration
def test_integration_tests_may_reach_loopback_only():
    with pytest.raises(NetworkBlocked):
        socket.getaddrinfo("api.openai.com", 443)
    socket.getaddrinfo("localhost", 5432)  # allowed (resolving only; nothing listens here)
