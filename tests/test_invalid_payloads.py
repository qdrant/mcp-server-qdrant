from unittest.mock import Mock

import pytest
from fastmcp import Client
from qdrant_client import models

from mcp_server_qdrant.embeddings.base import EmbeddingProvider
from mcp_server_qdrant.mcp_server import QdrantMCPServer
from mcp_server_qdrant.qdrant import Entry
from mcp_server_qdrant.settings import QdrantSettings, ToolSettings


@pytest.mark.parametrize("include_valid", [True, False])
async def test_search_skips_invalid_payloads(monkeypatch, include_valid):
    monkeypatch.setenv("QDRANT_URL", ":memory:")
    monkeypatch.setenv("COLLECTION_NAME", "mixed")
    # Avoid downloading an embedding model.
    provider = Mock(spec=EmbeddingProvider)
    provider.get_vector_name.return_value = "fake"
    provider.get_vector_size.return_value = 2
    provider.embed_query.return_value = [1.0, 0.0]
    server = QdrantMCPServer(
        tool_settings=ToolSettings(),
        qdrant_settings=QdrantSettings(),
        embedding_provider=provider,
    )
    connector = server.qdrant_connector
    payloads = [
        {"text": "missing document"},
        {"document": None},
        {"document": ["not text"]},
        {"document": "invalid metadata", "metadata": "not a dictionary"},
    ]
    valid = Entry(content="valid memory", metadata={"source": "test"})
    if include_valid:
        payloads.append({"document": valid.content, "metadata": valid.metadata})

    try:
        await connector._client.create_collection(
            "mixed",
            vectors_config={
                "fake": models.VectorParams(size=2, distance=models.Distance.COSINE)
            },
        )
        await connector._client.upsert(
            "mixed",
            points=[
                models.PointStruct(id=i, vector={"fake": [1.0, 0.0]}, payload=payload)
                for i, payload in enumerate(payloads, start=1)
            ],
        )
        results = await connector.search("memory")
        assert results == ([valid] if include_valid else [])
        assert results.skipped == 4

        async with Client(server) as client:
            result = await client.call_tool("qdrant-find", {"query": "memory"})
        text = " ".join(block.text for block in result.content)
        assert ("<entry><content>valid memory</content>" in text) == include_valid
        assert text.count("<entry>") == int(include_valid)
        assert "Note: 4 matching point(s) were left out" in text
    finally:
        await connector._client.close()
