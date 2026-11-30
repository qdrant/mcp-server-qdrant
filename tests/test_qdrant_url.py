"""
QDRANT_URL without a port: a startup warning when the URL looks like a reverse
proxy, and a connection error that shows the address the server tried.
"""

import logging
import socket
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from mcp_server_qdrant.mcp_server import QdrantMCPServer
from mcp_server_qdrant.qdrant import QdrantConnector, qdrant_address
from mcp_server_qdrant.settings import (
    EmbeddingProviderSettings,
    QdrantSettings,
    ToolSettings,
)

WARNING = "has a path but no port"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://example.com/qdrant", "https://example.com:6333/qdrant"),
        ("http://localhost", "http://localhost:6333"),
        ("https://xyz.cloud.qdrant.io", "https://xyz.cloud.qdrant.io:6333"),
        ("http://[::1]/qdrant", "http://[::1]:6333/qdrant"),
        ("https://example.com:443/qdrant", "https://example.com:443/qdrant"),
        ("http://localhost:7000", "http://localhost:7000"),
        (":memory:", ":memory:"),
    ],
)
def test_qdrant_address_writes_out_the_port(url, expected):
    assert qdrant_address(url) == expected


def make_connector(url: str) -> QdrantConnector:
    with patch("mcp_server_qdrant.qdrant.AsyncQdrantClient"):
        return QdrantConnector(url, None, "test", AsyncMock())


@pytest.mark.parametrize(
    "url",
    ["https://example.com/qdrant", "http://example.com/a/b/", "http://[::1]/qdrant"],
)
def test_warns_when_url_has_a_path_but_no_port(url, caplog):
    with caplog.at_level(logging.WARNING):
        make_connector(url)

    assert WARNING in caplog.text
    assert qdrant_address(url.rstrip("/")) in caplog.text


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com:443/qdrant",
        "http://localhost:6333",
        "http://localhost",
        "https://xyz.cloud.qdrant.io",
        ":memory:",
    ],
)
def test_no_warning_otherwise(url, caplog):
    with caplog.at_level(logging.WARNING):
        make_connector(url)

    assert WARNING not in caplog.text


def wrapped(source: Exception) -> ResponseHandlingException:
    """What qdrant-client raises when the HTTP request itself fails."""
    try:
        raise source
    except Exception as error:
        try:
            raise ResponseHandlingException(error)
        except ResponseHandlingException as wrapper:
            return wrapper


@pytest.mark.parametrize(
    "source",
    [
        httpx.ConnectError("All connection attempts failed"),
        httpx.ConnectTimeout(""),
    ],
)
def test_connection_failures_get_the_address(source):
    connector = make_connector("https://example.com/qdrant")

    message = connector.connection_error_message(wrapped(source))

    assert message is not None
    assert "Could not connect to Qdrant at https://example.com:6333/qdrant" in message
    assert "include the port in QDRANT_URL" in message


@pytest.mark.parametrize(
    "error",
    [
        # Qdrant was reached, but didn't answer in time: not a port problem.
        wrapped(httpx.ReadTimeout("")),
        # Qdrant answered with an error, which already says what went wrong.
        UnexpectedResponse(
            status_code=401,
            reason_phrase="Unauthorized",
            content=b"Invalid API key",
            headers=httpx.Headers(),
        ),
        ValueError("something else"),
    ],
)
def test_other_errors_are_left_alone(error):
    connector = make_connector("https://example.com/qdrant")

    assert connector.connection_error_message(error) is None


def test_in_memory_mode_gets_no_connection_message():
    connector = make_connector(":memory:")

    assert connector.connection_error_message(wrapped(httpx.ConnectError(""))) is None


def closed_port() -> int:
    """A local port with nothing listening on it, so connections are refused."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# The client also fails to check the server version, which it reports as a warning.
@pytest.mark.filterwarnings("ignore:Failed to obtain server version")
@pytest.mark.parametrize(
    ("tool", "arguments"),
    [("qdrant-find", {"query": "hello"}), ("qdrant-store", {"information": "hello"})],
)
async def test_tool_error_shows_the_address_when_nothing_answers(tool, arguments):
    url = f"http://127.0.0.1:{closed_port()}"
    server = QdrantMCPServer(
        tool_settings=ToolSettings(),
        qdrant_settings=QdrantSettings(QDRANT_URL=url, COLLECTION_NAME="test"),
        embedding_provider_settings=EmbeddingProviderSettings(),
    )

    async with Client(server) as client:
        with pytest.raises(ToolError) as excinfo:
            await client.call_tool(tool, arguments)

    assert str(excinfo.value).startswith(
        f"Error calling tool '{tool}': Could not connect to Qdrant at {url}. "
    )
