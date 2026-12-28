from sherloque.model_providers import BaseModelProvider

from .base import BaseEmbedder, EmbeddingConfig


class Embedder(BaseEmbedder):
    """Prefix queries and documents before sending them to the model provider."""

    def __init__(
        self,
        *,
        config: EmbeddingConfig,
        provider: BaseModelProvider,
    ):
        self.config = config
        self.provider = provider

    async def embed_query(
        self, query: str, *, query_prefix: str | None = None
    ) -> list[float]:
        prefix = self.config.query_prefix if query_prefix is None else query_prefix
        (vector,) = await self._embed([prefix + query])
        return vector

    async def embed_documents(self, documents: list[str]) -> list[list[float]]:
        if not documents:
            return []
        if self.config.document_prefix:
            documents = [self.config.document_prefix + text for text in documents]
        return await self._embed(documents)

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        return await self.provider.embed(
            documents=texts,
            model=self.config.model,
            dimensions=self.config.dim,
            normalize=self.config.normalize,
        )
