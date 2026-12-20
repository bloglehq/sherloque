from sqlalchemy.ext.asyncio import AsyncEngine

from sherloque.document import Document

from .config import Settings, get_async_engine, get_settings
from .crawler import *
from .embed import Embedder, EmbeddingConfig, QwenEmbedder
from .fuse import FusionStrategy, ReciprocalRankFusion
from .index import IndexConfig, PostgresIndex
from .metadata_filtering import parse_metadata_filter
from .model_providers import BaseModelProvider, OpenRouterModelProvider
from .rank import BaseReranker, CrossEncoderReRanker
from .retrieve import (
    BaseRetriever,
    BM25Retriever,
    BM25RetrieverConfig,
    RetrievalResult,
    RetrieverConfig,
    VectorRetriever,
)


def default_embedder(config: EmbeddingConfig, provider: BaseModelProvider) -> Embedder:
    return QwenEmbedder(config=config, provider=provider)


def default_fuser() -> FusionStrategy:
    return ReciprocalRankFusion()


def default_model_provider(config: IndexConfig, settings: Settings) -> BaseModelProvider:
    embedding = config.embedding
    return OpenRouterModelProvider(
        api_key=settings.openrouter_api_key,
        embed_model=embedding.model if embedding else settings.openrouter_embed_model,
        rerank_model=settings.openrouter_rerank_model,
    )


class Sherloque:
    def __init__(
        self,
        *,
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
        settings: Settings | None = None,
        engine: AsyncEngine | None = None,
        model_provider: BaseModelProvider | None = None,
    ) -> "Sherloque":
        """Open an index with BM25 and reciprocal rank fusion.

        Indexes with embeddings use QwenEmbedder for vector search with the
        index's configured model and also enable cross-encoder reranking.
        Pass components directly to Sherloque() for a custom pipeline.
        """
        engine = engine or get_async_engine()
        index = await PostgresIndex.open(engine=engine, schema=schema)
        retrievers: list[BaseRetriever] = [BM25Retriever(index, BM25RetrieverConfig())]
        rerankers: list[BaseReranker] = []

        embedding = index.config.embedding
        if embedding is not None:
            if model_provider is None:
                model_provider = default_model_provider(index.config, settings or get_settings())
            embedder = default_embedder(config=embedding, provider=model_provider)
            retrievers.append(VectorRetriever(index, RetrieverConfig(), embedder))
            rerankers.append(CrossEncoderReRanker(engine, model_provider))

        return cls(
            index=index,
            retrievers=retrievers,
            fuser=default_fuser(),
            rerankers=rerankers,
        )

    async def upsert(self, document: Document) -> None:
        """Insert or fully replace a lexical document with the same ID."""
        await self.index.upsert(document)

    async def delete(self, document_id: str) -> None:
        """Delete a document by public ID if present."""
        await self.index.delete(document_id)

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
        results = await self.retrieve_raw(query=query, where=where)
        return self.fuser.fuse(results)

    async def retrieve_raw(
        self, *, query: str, where: dict | None = None
    ) -> list[RetrievalResult]:
        """Return one result per enabled retriever, in configured order, before fusion.

        Each result keeps its retriever's document order, scores, and fusion weight.
        The same document can appear in multiple results.
        """
        parsed_where = parse_metadata_filter(where) if where else None
        results = []
        for retriever in self.retrievers:
            weight = retriever.config.weight
            if weight == 0:
                continue
            documents = await retriever.retrieve(query=query, where=parsed_where)
            results.append(RetrievalResult(documents, weight))
        return results


__all__ = [
    "EmbeddingConfig",
    "IndexConfig",
    "PostgresIndex",
    "Sherloque",
]
