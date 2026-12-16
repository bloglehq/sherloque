"""Search defaults for an existing index."""

from .config import Settings
from .fuse import FusionStrategy, ReciprocalRankFusion
from .index import IndexConfig
from .model_providers import BaseModelProvider, OpenRouterModelProvider


def default_fuser() -> FusionStrategy:
    return ReciprocalRankFusion()


def default_model_provider(config: IndexConfig, settings: Settings) -> BaseModelProvider:
    embedding = config.embedding
    return OpenRouterModelProvider(
        api_key=settings.openrouter_api_key,
        embed_model=embedding.model if embedding else settings.openrouter_embed_model,
        rerank_model=settings.openrouter_rerank_model,
    )
