from sherloque.model_providers import BaseModelProvider

from .base import BaseEmbedder, EmbeddingConfig


class QwenEmbedder(BaseEmbedder):
    """Apply Qwen3's retrieval instruction only to queries."""

    DEFAULT_INSTRUCTION = (
        "Given a search query, retrieve relevant documents that answer the query"
    )

    def __init__(
        self,
        *,
        config: EmbeddingConfig,
        provider: BaseModelProvider,
        instruction: str = DEFAULT_INSTRUCTION,
    ):
        """Pass an empty instruction to embed queries without formatting."""
        self.config = config
        self.provider = provider
        self.instruction = instruction

    async def embed_query(self, query: str) -> list[float]:
        if self.instruction:
            query = f"Instruct: {self.instruction}\nQuery: {query}"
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
