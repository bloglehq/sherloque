from sqlalchemy.ext.asyncio import AsyncEngine

from sherloque.document import Document

from .config import Settings, get_async_engine, get_settings
from .crawler import *
from .index import PostgresIndex
from .metadata_filtering import parse_metadata_filter
from .model_providers import BaseModelProvider, OpenRouterModelProvider
from .rank import CrossEncoderReRanker
from .retrieve import (
    BaseRetriever,
    BM25Retriever,
    BM25RetrieverConfig,
    VectorRetriever,
    VectorRetrieverConfig,
    reciprocal_rank_fusion,
)


class Sherloque:
    def __init__(
        self,
        index: PostgresIndex,
        retrievers: list[BaseRetriever],
        rankers: list[CrossEncoderReRanker],
    ):
        self.index = index
        self.retrievers = retrievers
        self.rankers = rankers

    @classmethod
    async def from_settings(
        cls,
        *,
        schema: str = "public",
        settings: Settings | None = None,
        engine: AsyncEngine | None = None,
        models: BaseModelProvider | None = None,
        bm25_config: BM25RetrieverConfig | None = None,
        vector_config: VectorRetrieverConfig | None = None,
    ) -> "Sherloque":
        """Build the default pipeline (BM25 + vector, fused, then reranked).

        Every piece comes from `settings` unless passed in. Use `__init__`
        directly for a pipeline with a different shape.
        """
        settings = settings or get_settings()
        engine = engine or get_async_engine()
        models = models or OpenRouterModelProvider(
            api_key=settings.openrouter_api_key,
            # Must match the model the stored documents were embedded with,
            # or vector scores are meaningless.
            embed_model=settings.openrouter_embed_model,
            rerank_model=settings.openrouter_rerank_model,
        )

        index = PostgresIndex(engine=engine, schema=schema)
        await index.initialize()

        return cls(
            index=index,
            retrievers=[
                BM25Retriever(index, bm25_config or BM25RetrieverConfig()),
                VectorRetriever(
                    index, vector_config or VectorRetrieverConfig(), models
                ),
            ],
            rankers=[CrossEncoderReRanker(engine, models)],
        )

    async def search(self, *, query: str, limit: int, where: dict | None = None):
        assert limit > 0, "`limit` has to be >0"

        fused_candidates = await self.retrieve_fused(query=query, where=where)
        return await self.rank(
            query=query,
            documents=fused_candidates,
            limit=limit,
        )

    async def rank(self, *, query: str, documents: list[Document], limit: int = 20):
        ranked = documents.copy()
        for ranker in self.rankers:
            ranked = await ranker.rank(
                query=query,
                candidates=ranked,
                top_k=limit,
            )
        return ranked[:limit]

    async def retrieve(
        self, *, query: str, where: dict | None = None
    ) -> list[list[Document]]:
        retrieved = []
        parsed_where = parse_metadata_filter(where) if where else None
        for retriever in self.retrievers:
            retrieved.append(await retriever.retrieve(query=query, where=parsed_where))
        return retrieved

    async def retrieve_fused(
        self, *, query: str, where: dict | None = None
    ) -> list[Document]:
        retrieved = await self.retrieve(query=query, where=where)
        return reciprocal_rank_fusion(retrieved)


__all__ = [
    "Sherloque",
]
