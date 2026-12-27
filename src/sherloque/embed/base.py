from abc import ABC, abstractmethod

from pydantic import BaseModel, Field


class EmbeddingConfig(BaseModel, frozen=True, extra="forbid", strict=True):
    model: str = Field(pattern=r"\S")
    dim: int = Field(gt=0)
    normalize: bool


class BaseEmbedder(ABC):
    """Embed queries and documents in the vector space described by config."""

    config: EmbeddingConfig

    @abstractmethod
    async def embed_query(self, query: str) -> list[float]:
        """Return one vector for a search query."""

    @abstractmethod
    async def embed_documents(self, documents: list[str]) -> list[list[float]]:
        """Return one vector per document in input order."""
