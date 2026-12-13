from sqlalchemy.ext.asyncio import AsyncEngine

from sherloque.document import Document

from .config import Settings, get_async_engine, get_settings
from .crawler import *
from .index import EmbeddingConfig, IndexConfig, PostgresIndex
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
        schema: str,
        settings: Settings | None = None,
        engine: AsyncEngine | None = None,
        models: BaseModelProvider | None = None,
        bm25_config: BM25RetrieverConfig | None = None,
        vector_config: VectorRetrieverConfig | None = None,
        rerank: bool | None = None,
    ) -> "Sherloque":
        """Open an index and select retrievers from its persisted capabilities.

        Reranking defaults to enabled for hybrid indexes and off for lexical ones.
        """
        engine = engine or get_async_engine()
        index = await PostgresIndex.open(engine=engine, schema=schema)
        embedding = index.config.embedding
        if vector_config is not None:
            index.config.require_embedding()
        if rerank is None:
            rerank = index.config.embeddings_enabled

        retrievers: list[BaseRetriever] = [
            BM25Retriever(index, bm25_config or BM25RetrieverConfig())
        ]
        rankers = []
        if embedding or rerank:
            if models is None:
                settings = settings or get_settings()
                models = OpenRouterModelProvider(
                    api_key=settings.openrouter_api_key,
                    embed_model=embedding.model if embedding else settings.openrouter_embed_model,
                    rerank_model=settings.openrouter_rerank_model,
                )
            if embedding:
                retrievers.append(
                    VectorRetriever(index, vector_config or VectorRetrieverConfig(), models)
                )
            if rerank:
                rankers.append(CrossEncoderReRanker(engine, models))
        return cls(index=index, retrievers=retrievers, rankers=rankers)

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
    "EmbeddingConfig",
    "IndexConfig",
    "PostgresIndex",
    "Sherloque",
]
