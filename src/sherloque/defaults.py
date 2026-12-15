"""Search defaults for an existing index."""

from .config import Settings
from .fuse import FusionStrategy, ReciprocalRankFusion
from .index import IndexConfig
from .model_providers import BaseModelProvider, OpenRouterModelProvider
from .rank import CrossEncoderRerankerConfig, RerankerConfig
from .retrieve import BM25RetrieverConfig, RetrieverConfig, VectorRetrieverConfig


def default_retrievers(config: IndexConfig) -> list[RetrieverConfig]:
    if config.embeddings_enabled:
        return [BM25RetrieverConfig(), VectorRetrieverConfig()]
    return [BM25RetrieverConfig()]


def default_fuser() -> FusionStrategy:
    return ReciprocalRankFusion()


def default_rerankers(config: IndexConfig) -> list[RerankerConfig]:
    return [CrossEncoderRerankerConfig()] if config.embeddings_enabled else []


def default_model_provider(config: IndexConfig, settings: Settings) -> BaseModelProvider:
    embedding = config.embedding
    return OpenRouterModelProvider(
        api_key=settings.openrouter_api_key,
        embed_model=embedding.model if embedding else settings.openrouter_embed_model,
        rerank_model=settings.openrouter_rerank_model,
    )
