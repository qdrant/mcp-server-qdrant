"""Protocol conformance and startup-isolation tests for QdrantMCPServer.

Covers raw JSON-RPC frames over an in-memory duplex stream pair (both the
2026-07-28 ``server/discover`` per-request envelope path and the 2025-11-25
``initialize`` handshake path), plus a cold-cache stdio subprocess smoke test
for the ``mcp_server_qdrant.main:main`` entrypoint.
"""

import json
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp.shared.message import SessionMessage
from mcp_types import jsonrpc_message_adapter

from mcp_server_qdrant.embeddings.base import EmbeddingProvider
from mcp_server_qdrant.mcp_server import QdrantMCPServer
from mcp_server_qdrant.settings import (
    EmbeddingProviderSettings,
    QdrantSettings,
    ToolSettings,
)

MODERN_VERSION = "2026-07-28"
HANDSHAKE_VERSION = "2025-11-25"
PROTOCOL_VERSION_META = "io.modelcontextprotocol/protocolVersion"
CLIENT_CAPABILITIES_META = "io.modelcontextprotocol/clientCapabilities"
SERVER_INFO_META = "io.modelcontextprotocol/serverInfo"


class _StubEmbeddingProvider(EmbeddingProvider):
    """Lightweight in-memory provider so protocol tests need no ONNX model."""

    async def embed_documents(self, documents: list[str]) -> list[list[float]]:
        return [[0.0] * 384 for _ in documents]

    async def embed_query(self, query: str) -> list[float]:
        return [0.0] * 384

    def get_vector_name(self) -> str:
        return "fast-stub"

    def get_vector_size(self) -> int:
        return 384


def _make_server(
    embedding_provider: EmbeddingProvider | None = None,
    embedding_provider_settings: EmbeddingProviderSettings | None = None,
) -> QdrantMCPServer:
    if embedding_provider is None and embedding_provider_settings is None:
        embedding_provider = _StubEmbeddingProvider()
    return QdrantMCPServer(
        tool_settings=ToolSettings(),
        qdrant_settings=QdrantSettings.model_validate(
            {"QDRANT_URL": ":memory:", "COLLECTION_NAME": "test"}
        ),
        embedding_provider_settings=embedding_provider_settings,
        embedding_provider=embedding_provider,
    )


def _modern_meta(version: str = MODERN_VERSION) -> dict[str, Any]:
    return {
        PROTOCOL_VERSION_META: version,
        CLIENT_CAPABILITIES_META: {},
    }


@asynccontextmanager
async def _open_raw_session(
    server: QdrantMCPServer,
) -> AsyncIterator[
    tuple[
        anyio.streams.memory.MemoryObjectSendStream[SessionMessage],
        anyio.streams.memory.MemoryObjectReceiveStream[SessionMessage],
    ]
]:
    client_to_server_send, client_to_server_recv = anyio.create_memory_object_stream[
        SessionMessage
    ](16)
    server_to_client_send, server_to_client_recv = anyio.create_memory_object_stream[
        SessionMessage
    ](16)

    low_level = server._mcp_server
    init_options = low_level.create_initialization_options()

    async with anyio.create_task_group() as tg:
        tg.start_soon(
            low_level.run,
            client_to_server_recv,
            server_to_client_send,
            init_options,
        )
        try:
            yield client_to_server_send, server_to_client_recv
        finally:
            await client_to_server_send.aclose()
            await server_to_client_send.aclose()
            tg.cancel_scope.cancel()


async def _send_and_receive(
    send: anyio.streams.memory.MemoryObjectSendStream[SessionMessage],
    recv: anyio.streams.memory.MemoryObjectReceiveStream[SessionMessage],
    payload: dict[str, Any],
    timeout_seconds: float = 2.0,
) -> dict[str, Any]:
    """Send a JSON-RPC request over an open in-memory session and correlate its reply."""
    msg = jsonrpc_message_adapter.validate_python(payload, by_name=False)
    await send.send(SessionMessage(msg))
    with anyio.fail_after(timeout_seconds):
        reply = await recv.receive()
    reply_dict = reply.message.model_dump(by_alias=True, exclude_none=True)
    assert reply_dict.get("id") == payload["id"]
    return reply_dict


async def test_modern_discover_before_handshake():
    """Verify 2026-07-28 server/discover payload and deterministic consecutive equality."""
    server = _make_server()
    expected_version = package_version("mcp-server-qdrant")

    async with _open_raw_session(server) as (send, recv):
        first = await _send_and_receive(
            send,
            recv,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "server/discover",
                "params": {"_meta": _modern_meta()},
            },
        )
        second = await _send_and_receive(
            send,
            recv,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "server/discover",
                "params": {"_meta": _modern_meta()},
            },
        )

    assert "result" in first, first
    assert "result" in second, second
    result = first["result"]
    second_result = second["result"]

    assert MODERN_VERSION in result["supportedVersions"]
    assert isinstance(result["ttlMs"], int) and result["ttlMs"] >= 0
    assert result["cacheScope"] in ("public", "private")
    assert isinstance(result["capabilities"], dict)
    assert "tools" in result["capabilities"]
    assert result["resultType"] == "complete"
    assert result["_meta"][SERVER_INFO_META]["name"] == "mcp-server-qdrant"
    assert result["_meta"][SERVER_INFO_META]["version"] == expected_version

    # Deterministic consecutive-response equality: the SDK's default ttlMs may
    # be 0, so this checks back-to-back payload stability rather than a positive
    # TTL window.
    assert second_result == result


async def test_modern_tools_list_envelope():
    server = _make_server()
    async with _open_raw_session(server) as (send, recv):
        resp = await _send_and_receive(
            send,
            recv,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/list",
                "params": {"_meta": _modern_meta()},
            },
        )

    assert "result" in resp, resp
    result = resp["result"]
    assert result["resultType"] == "complete"
    assert {t["name"] for t in result["tools"]} == {"qdrant-find", "qdrant-store"}


async def test_legacy_initialize_supported_version():
    server = _make_server()
    expected_version = package_version("mcp-server-qdrant")

    async with _open_raw_session(server) as (send, recv):
        resp = await _send_and_receive(
            send,
            recv,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": HANDSHAKE_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "test-client", "version": "1.0.0"},
                },
            },
        )
        notif = jsonrpc_message_adapter.validate_python(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            by_name=False,
        )
        await send.send(SessionMessage(notif))
        tools_resp = await _send_and_receive(
            send,
            recv,
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        )

    assert "result" in resp, resp
    result = resp["result"]
    assert result["protocolVersion"] == HANDSHAKE_VERSION
    assert result["serverInfo"]["name"] == "mcp-server-qdrant"
    assert result["serverInfo"]["version"] == expected_version
    assert {t["name"] for t in tools_resp["result"]["tools"]} == {
        "qdrant-find",
        "qdrant-store",
    }


async def test_legacy_initialize_unsupported_version_downgrades_promptly():
    server = _make_server()

    async with _open_raw_session(server) as (send, recv):
        resp = await _send_and_receive(
            send,
            recv,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "1999-01-01",
                    "capabilities": {},
                    "clientInfo": {"name": "test-client", "version": "1.0.0"},
                },
            },
        )

    assert "result" in resp, resp
    assert resp["result"]["protocolVersion"] == HANDSHAKE_VERSION
    assert resp["result"]["protocolVersion"] != "1999-01-01"


async def test_legacy_initialize_missing_protocol_version_returns_invalid_params():
    server = _make_server()

    async with _open_raw_session(server) as (send, recv):
        resp = await _send_and_receive(
            send,
            recv,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "capabilities": {},
                    "clientInfo": {"name": "test-client", "version": "1.0.0"},
                },
            },
        )

    assert "error" in resp, resp
    assert resp["error"]["code"] == -32602


async def test_versionless_discover_does_not_hang_under_mcp_sdk():
    """SDK boundary observation: versionless server/discover does not hang.

    Under pinned mcp==2.3.0, serve_dual_era_loop routes an opening request
    without params._meta to the legacy loop, returning -32601 (Method not
    found). This documents non-hanging rejection rather than claiming
    default-version discovery conformance.
    """
    server = _make_server()

    async with _open_raw_session(server) as (send, recv):
        resp = await _send_and_receive(
            send,
            recv,
            {"jsonrpc": "2.0", "id": 1, "method": "server/discover"},
        )

    assert "error" in resp, resp
    assert resp["error"]["code"] == -32601


async def test_server_startup_and_discovery_do_not_load_fastembed_model(
    monkeypatch: pytest.MonkeyPatch,
):
    """Startup, discovery, and legacy initialize must not instantiate TextEmbedding."""
    from fastembed import TextEmbedding

    def _forbid_init(self: Any, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("TextEmbedding.__init__ must not run before embedding")

    monkeypatch.setattr(TextEmbedding, "__init__", _forbid_init)

    server = _make_server(embedding_provider_settings=EmbeddingProviderSettings())

    async with _open_raw_session(server) as (send, recv):
        discover_resp = await _send_and_receive(
            send,
            recv,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "server/discover",
                "params": {"_meta": _modern_meta()},
            },
        )
        tools_resp = await _send_and_receive(
            send,
            recv,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list",
                "params": {"_meta": _modern_meta()},
            },
        )

    assert "result" in discover_resp
    assert "result" in tools_resp

    async with _open_raw_session(server) as (send, recv):
        init_resp = await _send_and_receive(
            send,
            recv,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "initialize",
                "params": {
                    "protocolVersion": HANDSHAKE_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "test-client", "version": "1.0.0"},
                },
            },
        )

    assert "result" in init_resp
    assert init_resp["result"]["protocolVersion"] == HANDSHAKE_VERSION


@pytest.mark.parametrize(
    ("request_payload", "expected_key", "expected_value"),
    [
        (
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "server/discover",
                "params": {"_meta": _modern_meta()},
            },
            "supportedVersions",
            MODERN_VERSION,
        ),
        (
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": HANDSHAKE_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "test-client", "version": "1.0.0"},
                },
            },
            "protocolVersion",
            HANDSHAKE_VERSION,
        ),
    ],
    ids=["modern-discover", "legacy-initialize"],
)
def test_stdio_entrypoint_answers_with_empty_cache(
    tmp_path: Path,
    request_payload: dict[str, Any],
    expected_key: str,
    expected_value: str,
):
    """Real stdio entrypoint answers discover/initialize without downloading weights."""
    env = os.environ.copy()
    env.pop("FASTMCP_SHOW_SERVER_BANNER", None)
    env["QDRANT_URL"] = ":memory:"
    env["COLLECTION_NAME"] = "test"
    env["FASTEMBED_CACHE_PATH"] = str(tmp_path)

    proc = subprocess.Popen(
        [sys.executable, "-c", "from mcp_server_qdrant.main import main; main()"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
    )
    try:
        stdout, stderr = proc.communicate(
            input=json.dumps(request_payload) + "\n",
            timeout=20,
        )
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise

    assert proc.returncode == 0, f"stderr: {stderr}"
    lines = [line for line in stdout.splitlines() if line.strip()]
    assert len(lines) == 1, f"unexpected stdout: {stdout!r} (stderr: {stderr!r})"
    reply = json.loads(lines[0])
    assert reply["id"] == 1
    assert expected_value in reply["result"][expected_key]
    # No model files were downloaded into the empty cache directory.
    assert list(tmp_path.iterdir()) == []
