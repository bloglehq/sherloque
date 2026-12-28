from abc import ABC, abstractmethod
from typing import Self

from pydantic import BaseModel, Field

QWEN3_QUERY_PREFIX = (
    "Instruct: Given a search query, retrieve relevant documents that answer the query"
    "\nQuery: "
)


def _default_query_prefix(data: dict) -> str:
    # Indexes created before prefixes were stored used this format for Qwen3.
    if "qwen3-embedding" in data.get("model", "").lower():
        return QWEN3_QUERY_PREFIX
    return ""


class EmbeddingConfig(BaseModel, frozen=True, extra="forbid", strict=True):
    """Prefix strings include any spaces or newlines before the input text."""

    model: str = Field(pattern=r"\S")
    dim: int = Field(gt=0)
    normalize: bool
    query_prefix: str = Field(default_factory=_default_query_prefix)
    document_prefix: str = ""

    @classmethod
    def qwen3(
        cls,
        *,
        model: str = "qwen/qwen3-embedding-4b",
        dim: int = 768,
        normalize: bool = True,
    ) -> Self:
        """Use Qwen3's retrieval instruction for queries and plain text for documents."""
        return cls(
            model=model,
            dim=dim,
            normalize=normalize,
            query_prefix=QWEN3_QUERY_PREFIX,
        )


class BaseEmbedder(ABC):
    """Embed queries and documents in the vector space described by config."""

    config: EmbeddingConfig

    @abstractmethod
    async def embed_query(
        self, query: str, *, query_prefix: str | None = None
    ) -> list[float]:
        """Use the configured prefix by default or pass an empty string to skip it."""

    @abstractmethod
    async def embed_documents(self, documents: list[str]) -> list[list[float]]:
        """Return one vector per document in input order."""
