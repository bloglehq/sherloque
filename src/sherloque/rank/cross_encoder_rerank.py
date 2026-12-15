from sqlalchemy.ext.asyncio import AsyncEngine

from sherloque.context import BuildContext
from sherloque.document import Document
from sherloque.model_providers import BaseModelProvider

from .base import BaseReranker, RerankerConfig


class CrossEncoderRerankerConfig(RerankerConfig):
    def build(self, context: BuildContext) -> "CrossEncoderReRanker":
        return CrossEncoderReRanker(context.index.engine, context.model_provider)


class CrossEncoderReRanker(BaseReranker):
    def __init__(self, engine: AsyncEngine, model_client: BaseModelProvider):
        self.engine = engine
        self.model_client = model_client

    async def rank(self, *, query: str, candidates: list[Document], top_k: int) -> list[Document]:
        if not candidates:
            return []

        doc_texts = [c.text for c in candidates]
        rerank_results = await self.model_client.rerank(
            query=query,
            documents=doc_texts,
        )
        return [
            candidates[i].model_copy(update={"score": score})
            for i, score in rerank_results[:top_k]
        ]


__all__ = [
    "CrossEncoderReRanker",
    "CrossEncoderRerankerConfig",
]
