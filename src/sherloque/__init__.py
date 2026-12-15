from sqlalchemy.ext.asyncio import AsyncEngine

from sherloque.document import Document

from .config import Settings, get_async_engine, get_settings
from .context import BuildContext
from .crawler import *
from .defaults import (
    default_fuser,
    default_model_provider,
    default_rerankers,
    default_retrievers,
)
from .fuse import FusionStrategy, Ranking
from .index import EmbeddingConfig, IndexConfig, PostgresIndex
from .metadata_filtering import parse_metadata_filter
from .model_providers import BaseModelProvider
from .rank import BaseReranker, RerankerConfig
from .retrieve import BaseRetriever, RetrieverConfig


class Sherloque:
    def __init__(
        self,
        index: PostgresIndex,
        retrievers: list[BaseRetriever],
        fuser: FusionStrategy,
        rerankers: list[BaseReranker],
    ):
        self.index = index
        self.retrievers = retrievers
        self.fuser = fuser
        self.rerankers = rerankers

    @classmethod
    async def from_settings(
        cls,
        schema: str,
        retrievers: list[RetrieverConfig] | None = None,
        fuser: FusionStrategy | None = None,
        rerankers: list[RerankerConfig] | None = None,
        settings: Settings | None = None,
        engine: AsyncEngine | None = None,
        model_provider: BaseModelProvider | None = None,
    ) -> "Sherloque":
        """Open an index and build retrievers and rerankers in the supplied order.

        By default, use BM25 and add vector search when the index has embeddings.
        Fuse results with reciprocal rank fusion by default. Hybrid indexes also
        default to cross-encoder reranking. Each stage can be overridden independently.
        Pass rerankers=[] to skip reranking. Zero-weight retrievers are skipped.
        """
        if retrievers is not None:
            retrievers = [config for config in retrievers if config.weight > 0]
            if not retrievers:
                raise ValueError("At least one retriever must have a positive weight")

        engine = engine or get_async_engine()
        index = await PostgresIndex.open(engine=engine, schema=schema)
        if retrievers is None:
            retrievers = default_retrievers(index.config)
        if fuser is None:
            fuser = default_fuser()
        if rerankers is None:
            rerankers = default_rerankers(index.config)

        def get_model_provider() -> BaseModelProvider:
            if model_provider is not None:
                return model_provider
            return default_model_provider(index.config, settings or get_settings())

        context = BuildContext(index=index, model_factory=get_model_provider)
        return cls(
            index=index,
            retrievers=[config.build(context) for config in retrievers],
            fuser=fuser,
            rerankers=[config.build(context) for config in rerankers],
        )

    async def search(self, *, query: str, limit: int, where: dict | None = None):
        assert limit > 0, "`limit` has to be >0"

        fused_candidates = await self.retrieve(query=query, where=where)
        return await self.rank(
            query=query,
            documents=fused_candidates,
            limit=limit,
        )

    async def rank(self, *, query: str, documents: list[Document], limit: int = 20):
        ranked = documents.copy()
        for position, reranker in enumerate(self.rerankers, start=1):
            ranked = await reranker.rank(
                query=query,
                candidates=ranked,
                top_k=limit if position == len(self.rerankers) else len(ranked),
            )
        return ranked[:limit]

    async def retrieve(
        self, *, query: str, where: dict | None = None
    ) -> list[Document]:
        """Return the fused results before reranking and the final result limit."""
        rankings = await self.retrieve_rankings(query=query, where=where)
        return self.fuser.fuse(rankings)

    async def retrieve_rankings(
        self, *, query: str, where: dict | None = None
    ) -> list[Ranking]:
        """Return one raw ranking per enabled retriever in configured order.

        Each ranking preserves the retriever's scores and can be reused across
        fusion strategies without repeating retrieval.
        """
        parsed_where = parse_metadata_filter(where) if where else None
        rankings = []
        for retriever in self.retrievers:
            weight = retriever.config.weight
            if weight == 0:
                continue
            documents = await retriever.retrieve(query=query, where=parsed_where)
            rankings.append(Ranking(documents, weight, source=type(retriever).__name__))
        return rankings


__all__ = [
    "BuildContext",
    "EmbeddingConfig",
    "IndexConfig",
    "PostgresIndex",
    "Sherloque",
]
