import json
import logging
import uuid
from collections.abc import Iterable
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from mcp_server_qdrant.embeddings.base import EmbeddingProvider
from mcp_server_qdrant.settings import METADATA_PATH

logger = logging.getLogger(__name__)

Metadata = dict[str, Any]
ArbitraryFilter = dict[str, Any]

# The default of the Qdrant client's `port` setting. The client uses it for any URL
# without a port, even an https one.
DEFAULT_QDRANT_PORT = 6333


def qdrant_address(url: str) -> str:
    """
    The address the Qdrant client connects to for this URL, with the port written
    out: `https://example.com/qdrant` becomes `https://example.com:6333/qdrant`.
    Anything that isn't an http(s) URL, such as ":memory:", is returned unchanged.
    """
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        return url
    try:
        if parts.port is not None:
            return url
    except ValueError:
        # Not a valid port; the client reports that itself.
        return url
    return urlunsplit(parts._replace(netloc=f"{parts.netloc}:{DEFAULT_QDRANT_PORT}"))


def _has_path_but_no_port(url: str) -> bool:
    """
    True for an http(s) URL with a path and no port, such as
    `https://example.com/qdrant`. Qdrant itself is served at the root, so a path
    usually means a reverse proxy, which rarely listens on 6333.
    """
    parts = urlsplit(url)
    return (
        parts.scheme in ("http", "https")
        and parts.path not in ("", "/")
        and qdrant_address(url) != url
    )


class Entry(BaseModel):
    """
    A single entry in the Qdrant collection.
    """

    content: str
    metadata: Metadata | None = None
    score: float | None = None


class SearchResults(list[Entry]):
    """
    The entries found by a search. It is a plain list of entries, plus the
    number of matching points that were skipped because their payload has no
    "document" field.
    """

    def __init__(self, entries: Iterable[Entry] = (), skipped: int = 0):
        super().__init__(entries)
        self.skipped = skipped


class IncompatibleCollectionError(ValueError):
    """
    The collection's vectors do not match the configured embedding model.
    """


class QdrantConnector:
    """
    Encapsulates the connection to a Qdrant server and all the methods to interact with it.
    :param qdrant_url: The URL of the Qdrant server.
    :param qdrant_api_key: The API key to use for the Qdrant server.
    :param collection_name: The name of the default collection to use. If not provided, each tool will require
                            the collection name to be provided.
    :param embedding_provider: The embedding provider to use.
    :param qdrant_local_path: The path to the storage directory for the Qdrant client, if local mode is used.
    :param deduplicate: If True, point IDs are derived from the content and metadata, so storing the same
                        entry twice overwrites it instead of creating a duplicate.
    """

    def __init__(
        self,
        qdrant_url: str | None,
        qdrant_api_key: str | None,
        collection_name: str | None,
        embedding_provider: EmbeddingProvider,
        qdrant_local_path: str | None = None,
        field_indexes: dict[str, models.PayloadSchemaType] | None = None,
        deduplicate: bool = False,
    ):
        self._qdrant_url = qdrant_url.rstrip("/") if qdrant_url else None
        if self._qdrant_url and _has_path_but_no_port(self._qdrant_url):
            logger.warning(
                "QDRANT_URL has a path but no port, so the server connects to %s. "
                "If Qdrant is behind a reverse proxy, include the proxy's port in "
                "QDRANT_URL, for example https://example.com:443/qdrant.",
                qdrant_address(self._qdrant_url),
            )
        self._qdrant_api_key = qdrant_api_key
        self._default_collection_name = collection_name
        self._embedding_provider = embedding_provider
        self._client = AsyncQdrantClient(
            location=qdrant_url, api_key=qdrant_api_key, path=qdrant_local_path
        )
        self._field_indexes = field_indexes
        self._deduplicate = deduplicate
        # Local mode ignores payload indexes: it never reports them and warns
        # every time one is created.
        self._is_local = qdrant_local_path is not None or qdrant_url == ":memory:"

    def connection_error_message(self, error: BaseException) -> str | None:
        """
        If the error means nothing answered at the Qdrant address (the connection
        was refused or timed out before it was made), describe it with the address
        the server tried, port included. Return None for any other error, including
        errors that Qdrant itself sent back, which already say what went wrong.
        """
        if not self._qdrant_url or self._qdrant_url == ":memory:":
            return None
        seen: set[int] = set()
        current: BaseException | None = error
        while current is not None and id(current) not in seen:
            if isinstance(current, (httpx.ConnectError, httpx.ConnectTimeout)):
                return (
                    f"Could not connect to Qdrant at {qdrant_address(self._qdrant_url)}. "
                    "Check that Qdrant is running and reachable at this address. If it "
                    "listens on another port or sits behind a proxy, include the port "
                    "in QDRANT_URL."
                )
            seen.add(id(current))
            current = current.__cause__ or current.__context__
        return None

    async def get_collection_names(self) -> list[str]:
        """
        Get the names of all collections in the Qdrant server.
        :return: A list of collection names.
        """
        response = await self._client.get_collections()
        return [collection.name for collection in response.collections]

    async def store(self, entry: Entry, *, collection_name: str | None = None):
        """
        Store some information in the Qdrant collection, along with the specified metadata.
        :param entry: The entry to store in the Qdrant collection.
        :param collection_name: The name of the collection to store the information in, optional. If not provided,
                                the default collection is used.
        """
        collection_name = collection_name or self._default_collection_name
        assert collection_name is not None
        await self._ensure_collection_exists(collection_name)

        # Embed the document
        # ToDo: instead of embedding text explicitly, use `models.Document`,
        # it should unlock usage of server-side inference.
        embeddings = await self._embedding_provider.embed_documents([entry.content])

        # Add to Qdrant
        vector_name = self._embedding_provider.get_vector_name()
        payload = {"document": entry.content, METADATA_PATH: entry.metadata}
        await self._client.upsert(
            collection_name=collection_name,
            points=[
                models.PointStruct(
                    id=self._point_id(entry),
                    vector={vector_name: embeddings[0]},
                    payload=payload,
                )
            ],
        )

    async def search(
        self,
        query: str,
        *,
        collection_name: str | None = None,
        limit: int = 10,
        query_filter: models.Filter | None = None,
        score_threshold: float | None = None,
    ) -> SearchResults:
        """
        Find points in the Qdrant collection. If there are no entries found, an empty list is returned.
        Points without a "document" field in their payload are skipped and counted in
        ``SearchResults.skipped``.
        :param query: The query to use for the search.
        :param collection_name: The name of the collection to search in, optional. If not provided,
                                the default collection is used.
        :param limit: The maximum number of entries to return.
        :param query_filter: The filter to apply to the query, if any.
        :param score_threshold: Minimal score a result must have to be returned, if any.

        :return: The entries found.
        """
        collection_name = collection_name or self._default_collection_name
        assert collection_name is not None
        collection_info = await self._get_collection(collection_name)
        if collection_info is None:
            return SearchResults()
        self._check_vectors(collection_name, collection_info)
        # In read-only mode, search is the only call that reaches the collection.
        await self._create_missing_indexes(collection_name, collection_info)

        # Embed the query
        # ToDo: instead of embedding text explicitly, use `models.Document`,
        # it should unlock usage of server-side inference.

        query_vector = await self._embedding_provider.embed_query(query)
        vector_name = self._embedding_provider.get_vector_name()

        # Search in Qdrant
        search_results = await self._client.query_points(
            collection_name=collection_name,
            query=query_vector,
            using=vector_name,
            limit=limit,
            query_filter=query_filter,
            score_threshold=score_threshold,
        )

        results = SearchResults()
        for point in search_results.points:
            payload = point.payload or {}
            if "document" not in payload:
                results.skipped += 1
                continue
            results.append(
                Entry(
                    content=payload["document"],
                    metadata=payload.get("metadata"),
                    score=point.score,
                )
            )
        if results.skipped:
            logger.warning(
                "Skipped %d point(s) without a 'document' payload field in collection %r",
                results.skipped,
                collection_name,
            )
        return results

    async def _get_collection(
        self, collection_name: str
    ) -> models.CollectionInfo | None:
        """
        Get the collection's info, or None if it does not exist. This replaces a
        separate existence check, so validating the collection costs no extra request.
        """
        try:
            return await self._client.get_collection(collection_name)
        except UnexpectedResponse as e:
            # Remote mode: the server returns 404 for a missing collection.
            if e.status_code == 404:
                return None
            raise
        except ValueError as e:
            # Local mode raises ValueError("Collection ... not found").
            if "not found" in str(e).lower():
                return None
            raise

    def _check_vectors(
        self, collection_name: str, collection_info: models.CollectionInfo
    ) -> None:
        """
        Raise a clear error if the collection has no vector with the name and size
        that the embedding model produces. Without this check, Qdrant rejects the
        request with a cryptic "Not existing vector name" or dimension error.
        """
        expected_name = self._embedding_provider.get_vector_name()
        expected_size = self._embedding_provider.get_vector_size()
        vectors = collection_info.config.params.vectors

        if isinstance(vectors, dict):
            params = vectors.get(expected_name)
            if params is not None and params.size == expected_size:
                return
            names = ", ".join(
                f"'{name}' (size {p.size})" for name, p in vectors.items()
            )
            found = f"named vectors {names}" if names else "no dense vectors"
        elif vectors is not None:
            found = f"a single unnamed vector (size {vectors.size})"
        else:
            found = "no dense vectors"

        raise IncompatibleCollectionError(
            f"Collection '{collection_name}' does not match the embedding model this "
            f"server uses. The server needs a vector named '{expected_name}' with size "
            f"{expected_size}, but the collection has {found}. The vector name and size "
            "come from EMBEDDING_MODEL: use the model the collection was created with, "
            "or use a different collection."
        )

    def _point_id(self, entry: Entry) -> str:
        """
        Generate the ID of the point to store. Random by default, deterministic if deduplication is enabled.
        :param entry: The entry to generate the ID for.
        :return: The point ID.
        """
        if not self._deduplicate:
            return uuid.uuid4().hex
        key = json.dumps([entry.content, entry.metadata], sort_keys=True)
        return uuid.uuid5(uuid.NAMESPACE_OID, key).hex

    async def _create_missing_indexes(
        self, collection_name: str, collection_info: models.CollectionInfo
    ) -> None:
        """
        Create the payload indexes for the filterable fields that the collection
        doesn't have yet. The collection may predate a filterable field, or may have
        been created outside this server. Without the index, filtering is slow, and
        collections in strict mode, the default on Qdrant Cloud, reject the filter.

        If the API key isn't allowed to create indexes, log a warning and carry on.
        """
        if not self._field_indexes or self._is_local:
            return
        existing = collection_info.payload_schema or {}
        for field_name, field_type in self._field_indexes.items():
            if field_name in existing:
                continue
            try:
                await self._client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema=field_type,
                )
            except UnexpectedResponse as e:
                if e.status_code != 403:
                    raise
                logger.warning(
                    "Collection %r has no payload index on %r, and the API key is not "
                    "allowed to create one. Filters on this field may fail: create the "
                    "index with a key that has write access to the collection.",
                    collection_name,
                    field_name,
                )
                # Every other index would be refused the same way.
                return

    async def _ensure_collection_exists(self, collection_name: str):
        """
        Ensure that the collection exists, creating it if necessary.

        Safe against concurrent callers: the check-then-create window is not
        atomic against the server, so two callers can both see the collection
        as missing and both attempt to create it. The loser gets a "collection
        already exists" error, which we treat as success because the
        collection now exists.

        :param collection_name: The name of the collection to ensure exists.
        """
        collection_info = await self._get_collection(collection_name)
        if collection_info is not None:
            self._check_vectors(collection_name, collection_info)
            await self._create_missing_indexes(collection_name, collection_info)
            return

        vector_size = self._embedding_provider.get_vector_size()
        vector_name = self._embedding_provider.get_vector_name()

        try:
            await self._client.create_collection(
                collection_name=collection_name,
                vectors_config={
                    vector_name: models.VectorParams(
                        size=vector_size,
                        distance=models.Distance.COSINE,
                    )
                },
            )
        except ValueError as e:
            # Local mode raises ValueError("Collection ... already exists")
            # when another caller wins the race between us. Treat as success.
            if "already exists" not in str(e).lower():
                raise
        except UnexpectedResponse as e:
            # Remote mode: server returns 409 Conflict on duplicate create.
            if e.status_code != 409:
                raise

        # Creating a payload index that already exists succeeds, so callers
        # that lost the race above can safely repeat this.
        if self._field_indexes:
            for field_name, field_type in self._field_indexes.items():
                await self._client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema=field_type,
                )
