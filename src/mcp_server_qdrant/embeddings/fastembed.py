import asyncio
import threading

from fastembed import TextEmbedding

from mcp_server_qdrant.embeddings.base import EmbeddingProvider


def _resolve_embedding_size(model_name: str) -> int:
    """Resolve and validate a model's vector dimension via FastEmbed's public catalog."""
    target = model_name.lower()
    for entry in TextEmbedding.list_supported_models():
        if str(entry.get("model", "")).lower() == target:
            dim = entry.get("dim")
            if isinstance(dim, int) and not isinstance(dim, bool):
                return dim
            raise ValueError(
                f"Model {model_name} has no integer embedding dimension in TextEmbedding."
            )
    raise ValueError(
        f"Model {model_name} is not supported in TextEmbedding. "
        "Please check the supported models using `TextEmbedding.list_supported_models()`"
    )


class FastEmbedProvider(EmbeddingProvider):
    """
    FastEmbed implementation of the embedding provider.
    :param model_name: The name of the FastEmbed model to use. Treated as
                       construction-time configuration; changing it after
                       initialization is unsupported.
    """

    def __init__(self, model_name: str):
        self._model_name = model_name
        # Validate the model name and cache its dimension offline without
        # downloading or loading ONNX weights at startup.
        self._vector_size: int = _resolve_embedding_size(model_name)
        self._embedding_model: TextEmbedding | None = None
        self._model_lock = threading.Lock()

    @property
    def model_name(self) -> str:
        """Configured FastEmbed model name (read-only after construction)."""
        return self._model_name

    @property
    def embedding_model(self) -> TextEmbedding:
        """Lazily instantiate the underlying FastEmbed model on first use.

        Deferring ``TextEmbedding(...)`` until embeddings are needed prevents
        model downloads and ONNX initialization from blocking MCP server startup
        before ``server/discover`` or ``initialize`` can be served.

        Note: direct first-time property reads are synchronous and may block
        on model download/ONNX initialization; async callers should invoke
        :meth:`embed_documents` or :meth:`embed_query` (or offload access to an
        executor) rather than reading this property directly on an event loop.
        Any model assigned via the setter must match ``self.model_name``'s
        vector name and dimension.
        """
        model = self._embedding_model
        if model is None:
            with self._model_lock:
                model = self._embedding_model
                if model is None:
                    model = TextEmbedding(self._model_name)
                    self._embedding_model = model
        return model

    @embedding_model.setter
    def embedding_model(self, value: TextEmbedding | None) -> None:
        if value is not None:
            assigned_name = getattr(value, "model_name", None)
            if (
                isinstance(assigned_name, str)
                and assigned_name
                and assigned_name.lower() != self._model_name.lower()
            ):
                raise ValueError(
                    f"Replacement model {assigned_name!r} does not match "
                    f"configured model {self._model_name!r}."
                )
        with self._model_lock:
            self._embedding_model = value

    async def embed_documents(self, documents: list[str]) -> list[list[float]]:
        """Embed a list of documents into vectors."""
        # Run in a thread pool since FastEmbed is synchronous
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None, lambda: list(self.embedding_model.passage_embed(documents))
        )
        return [embedding.tolist() for embedding in embeddings]

    async def embed_query(self, query: str) -> list[float]:
        """Embed a query into a vector."""
        # Run in a thread pool since FastEmbed is synchronous
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None, lambda: list(self.embedding_model.query_embed([query]))
        )
        return embeddings[0].tolist()

    def get_vector_name(self) -> str:
        """
        Return the name of the vector for the Qdrant collection.
        Important: This is compatible with the FastEmbed logic used before 0.6.0.
        """
        model_name = self.model_name.split("/")[-1].lower()
        return f"fast-{model_name}"

    def get_vector_size(self) -> int:
        """Get the size of the vector for the Qdrant collection."""
        return self._vector_size
