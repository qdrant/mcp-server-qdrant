import asyncio
import threading

from fastembed import ImageEmbedding, TextEmbedding
from fastembed.common.model_description import DenseModelDescription

from mcp_server_qdrant.embeddings.base import EmbeddingProvider


class FastEmbedProvider(EmbeddingProvider):
    """
    FastEmbed implementation of the embedding provider.
    :param model_name: The name of the FastEmbed model to use.
    """

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.embedding_model = TextEmbedding(model_name)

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
        model_name = self.embedding_model.model_name.split("/")[-1].lower()
        return f"fast-{model_name}"

    def get_vector_size(self) -> int:
        """Get the size of the vector for the Qdrant collection."""
        model_description: DenseModelDescription = (
            self.embedding_model._get_model_description(self.model_name)
        )
        return model_description.dim


class FastEmbedImageProvider(EmbeddingProvider):
    """
    CLIP, which puts images and text in one vector space, so text can find images.
    Documents are paths of image files, and queries are text. Each model is loaded,
    and downloaded if necessary, the first time it is used.
    """

    IMAGE_MODEL = "Qdrant/clip-ViT-B-32-vision"
    TEXT_MODEL = "Qdrant/clip-ViT-B-32-text"

    def __init__(self) -> None:
        self._image_model: ImageEmbedding | None = None
        self._text_model: TextEmbedding | None = None
        self._lock = threading.Lock()

    async def embed_documents(self, documents: list[str]) -> list[list[float]]:
        """Embed a list of image files into vectors."""
        return await asyncio.to_thread(self._embed_images, documents)

    async def embed_query(self, query: str) -> list[float]:
        """Embed a text query into a vector."""
        return await asyncio.to_thread(self._embed_text, query)

    def _embed_images(self, paths: list[str]) -> list[list[float]]:
        with self._lock:
            if self._image_model is None:
                self._image_model = ImageEmbedding(self.IMAGE_MODEL)
        return [embedding.tolist() for embedding in self._image_model.embed(paths)]

    def _embed_text(self, query: str) -> list[float]:
        with self._lock:
            if self._text_model is None:
                self._text_model = TextEmbedding(self.TEXT_MODEL)
        return next(iter(self._text_model.query_embed(query))).tolist()

    def get_vector_name(self) -> str:
        """Get the name of the vector for the Qdrant collection."""
        return "fast-clip-vit-b-32-vision"

    def get_vector_size(self) -> int:
        """Get the size of the vector for the Qdrant collection."""
        return 512
