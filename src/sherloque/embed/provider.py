from sherloque.model_providers import BaseModelProvider

from .base import BaseEmbedder, EmbeddingConfig


class Embedder(BaseEmbedder):
    """Send plain query and document text to a model provider."""

    def __init__(self, *, config: EmbeddingConfig, provider: BaseModelProvider):
        self.config = config
        self.provider = provider

    async def embed_query(self, query: str) -> list[float]:
        (vector,) = await self._embed([query])
        return vector

    async def embed_documents(self, documents: list[str]) -> list[list[float]]:
        if not documents:
            return []
        return await self._embed(documents)

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        return await self.provider.embed(
            documents=texts,
            model=self.config.model,
            dimensions=self.config.dim,
            normalize=self.config.normalize,
        )
