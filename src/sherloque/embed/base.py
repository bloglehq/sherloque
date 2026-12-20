from pydantic import BaseModel, Field

from sherloque.model_providers import BaseModelProvider


class EmbeddingConfig(BaseModel, frozen=True, extra="forbid", strict=True):
    model: str = Field(pattern=r"\S")
    dim: int = Field(gt=0)
    normalize: bool


class Embedder:
    """Embed queries and documents with the same model and vector settings."""

    def __init__(self, config: EmbeddingConfig, provider: BaseModelProvider):
        self.config = config
        self.provider = provider

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single query."""
        (vector,) = await self._embed([query])
        return vector

    async def embed_documents(self, documents: list[str]) -> list[list[float]]:
        """Embed document texts in input order without a query instruction."""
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
