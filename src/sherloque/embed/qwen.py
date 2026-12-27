from sherloque.model_providers import BaseModelProvider

from .base import EmbeddingConfig
from .provider import Embedder


class QwenEmbedder(Embedder):
    """Apply Qwen3's retrieval instruction only to queries."""

    DEFAULT_INSTRUCTION = (
        "Given a search query, retrieve relevant documents that answer the query"
    )

    def __init__(
        self,
        *,
        config: EmbeddingConfig,
        provider: BaseModelProvider,
        instruction: str | None = None,
    ):
        """Use the default instruction for None and skip formatting for an empty string."""
        super().__init__(config=config, provider=provider)
        self.instruction = self.DEFAULT_INSTRUCTION if instruction is None else instruction

    async def embed_query(self, query: str) -> list[float]:
        if self.instruction:
            query = f"Instruct: {self.instruction}\nQuery: {query}"
        return await super().embed_query(query)
