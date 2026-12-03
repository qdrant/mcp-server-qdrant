"""
Some MCP clients, such as Claude Code and Cursor, sometimes send the `metadata`
argument of qdrant-store as a JSON string instead of an object. The server
accepts a string that encodes an object and still rejects anything else.
"""

import json
import uuid

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from mcp_server_qdrant.mcp_server import QdrantMCPServer
from mcp_server_qdrant.settings import (
    EmbeddingProviderSettings,
    QdrantSettings,
    ToolSettings,
)

METADATA = {"lang": "python", "tags": ["a", "b"], "nested": {"year": 2026}}


def nested(levels: int) -> str:
    """A JSON object string nested this many levels deep: {"a":{"a":...1...}}."""
    return '{"a":' * levels + "1" + "}" * levels


@pytest.fixture
def server():
    return QdrantMCPServer(
        tool_settings=ToolSettings(),
        qdrant_settings=QdrantSettings(
            QDRANT_URL=":memory:", COLLECTION_NAME=f"metadata_{uuid.uuid4().hex}"
        ),
        embedding_provider_settings=EmbeddingProviderSettings(),
    )


async def stored_metadata(client: Client) -> dict | None:
    found = await client.call_tool("qdrant-find", {"query": "hello"})
    # The header line, then one formatted entry.
    _, entry = json.loads(found.content[0].text)
    raw = entry.split("<metadata>")[1].split("</metadata>")[0]
    return json.loads(raw) if raw else None


async def test_schema_still_asks_for_an_object(server):
    """Clients must keep sending objects: the string form is only tolerated."""
    async with Client(server) as client:
        tools = await client.list_tools()
    store = next(tool for tool in tools if tool.name == "qdrant-store")

    schema = store.input_schema["properties"]["metadata"]
    assert schema["anyOf"] == [
        {"additionalProperties": True, "type": "object"},
        {"type": "null"},
    ]


@pytest.mark.parametrize(
    "metadata", [METADATA, json.dumps(METADATA)], ids=["object", "json-string"]
)
async def test_object_and_json_string_store_the_same_metadata(server, metadata):
    async with Client(server) as client:
        await client.call_tool(
            "qdrant-store", {"information": "hello", "metadata": metadata}
        )
        assert await stored_metadata(client) == METADATA


async def test_json_string_nested_200_levels_is_accepted(server):
    """200 levels is the parser's limit, far beyond any real metadata."""
    async with Client(server) as client:
        await client.call_tool(
            "qdrant-store", {"information": "hello", "metadata": nested(200)}
        )
        assert await stored_metadata(client) == json.loads(nested(200))


async def test_no_metadata_still_works(server):
    async with Client(server) as client:
        await client.call_tool("qdrant-store", {"information": "hello"})
        assert await stored_metadata(client) is None


@pytest.mark.parametrize(
    "metadata",
    [
        "just a note",
        "[1, 2]",
        '"quoted"',
        "42",
        "null",
        "{not json",
        # Python's json accepts these, standard JSON doesn't.
        '{"x": NaN}',
        '{"x": Infinity}',
        '{"x": -Infinity}',
        # Nested far beyond the parser's limit of 200 levels.
        nested(100_000),
        nested(201),
        ["a"],
        42,
    ],
    ids=lambda value: str(value)[:20],
)
async def test_values_that_are_not_objects_are_still_rejected(server, metadata):
    async with Client(server) as client:
        with pytest.raises(ToolError, match="valid dictionary"):
            await client.call_tool(
                "qdrant-store", {"information": "hello", "metadata": metadata}
            )
