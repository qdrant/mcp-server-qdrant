import asyncio
import uuid
from unittest.mock import patch

import pytest
from qdrant_client import models

from mcp_server_qdrant.embeddings.fastembed import FastEmbedProvider
from mcp_server_qdrant.qdrant import IncompatibleCollectionError, QdrantConnector


@pytest.fixture
async def embedding_provider():
    return FastEmbedProvider(model_name="sentence-transformers/all-MiniLM-L6-v2")


@pytest.mark.asyncio
async def test_ensure_collection_exists_survives_toctou_race(embedding_provider):
    """
    Regression test for the TOCTOU race in _ensure_collection_exists.

    Against a real Qdrant server (REST or gRPC), two concurrent store() calls
    into a not-yet-existing collection can both see the collection missing at
    the check step, and then both call create_collection. The second one is
    rejected by the server with an "already exists" error.

    Local ":memory:" mode does not reproduce this because its awaits do not
    yield inside the check-create window, so we force the interleaving by
    returning None from the initial _get_collection checks, mimicking the
    network race window a real server exposes.
    """
    collection_name = f"race_{uuid.uuid4().hex}"
    connector = QdrantConnector(
        qdrant_url=":memory:",
        qdrant_api_key=None,
        collection_name=collection_name,
        embedding_provider=embedding_provider,
    )

    real_get_collection = connector._get_collection
    initial_checks = 0
    all_checked = asyncio.Event()

    async def racy_get_collection(name: str):
        nonlocal initial_checks
        if initial_checks < 3:
            initial_checks += 1
            if initial_checks == 3:
                all_checked.set()
            await all_checked.wait()
            return None
        return await real_get_collection(name)

    with (
        patch.object(connector, "_get_collection", side_effect=racy_get_collection),
        patch.object(
            connector._client,
            "create_collection",
            wraps=connector._client.create_collection,
        ) as create_spy,
    ):
        await asyncio.gather(
            connector._ensure_collection_exists(collection_name),
            connector._ensure_collection_exists(collection_name),
            connector._ensure_collection_exists(collection_name),
        )

    assert create_spy.await_count == 3


@pytest.mark.asyncio
async def test_ensure_collection_exists_validates_vectors_after_race(
    embedding_provider,
):
    """If another caller created an incompatible collection during the race, raise."""
    collection_name = f"race_bad_{uuid.uuid4().hex}"
    connector = QdrantConnector(
        qdrant_url=":memory:",
        qdrant_api_key=None,
        collection_name=collection_name,
        embedding_provider=embedding_provider,
    )
    await connector._client.create_collection(
        collection_name,
        vectors_config=models.VectorParams(size=16, distance=models.Distance.COSINE),
    )

    real_get_collection = connector._get_collection
    first_call = True

    async def racy_get_collection(name: str):
        nonlocal first_call
        if first_call:
            first_call = False
            return None
        return await real_get_collection(name)

    with (
        patch.object(connector, "_get_collection", side_effect=racy_get_collection),
        pytest.raises(IncompatibleCollectionError),
    ):
        await connector._ensure_collection_exists(collection_name)
