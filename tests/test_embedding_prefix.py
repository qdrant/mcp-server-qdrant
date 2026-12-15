import asyncio
from unittest.mock import patch

from mcp_server_qdrant.embeddings.factory import create_embedding_provider
from mcp_server_qdrant.settings import EmbeddingProviderSettings


def test_query_only_prefix(monkeypatch):
    monkeypatch.setenv("EMBEDDING_MODEL", "example")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "fastembed")
    for prefix in ("", "Instruct: find code\nQuery:"):
        monkeypatch.delenv("EMBEDDING_QUERY_PREFIX", raising=False)
        if prefix:
            monkeypatch.setenv("EMBEDDING_QUERY_PREFIX", prefix)
        with patch("mcp_server_qdrant.embeddings.fastembed.TextEmbedding") as model:
            provider = create_embedding_provider(EmbeddingProviderSettings())
            model.return_value.query_embed.return_value = [model.return_value]
            asyncio.run(provider.embed_query("find"))
            asyncio.run(provider.embed_documents(["source"]))
            model.return_value.query_embed.assert_called_once_with([prefix + "find"])
            model.return_value.passage_embed.assert_called_once_with(["source"])
