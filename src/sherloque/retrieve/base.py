from abc import ABC, abstractmethod
from dataclasses import dataclass

from sherloque.document import Document
from sherloque.metadata_filtering import MetadataFilterTreeNode
from sherloque.utils import validate_weight


@dataclass(kw_only=True)
class RetrieverConfig:
    """Relative fusion weight and candidate count. A zero weight skips retrieval."""

    weight: float = 1.0
    top_k: int = 10

    def __post_init__(self) -> None:
        validate_weight(self.weight)


@dataclass(frozen=True)
class RetrievalResult:
    """One retriever's documents in their original order and its fusion weight."""

    documents: list[Document]
    weight: float = 1.0

    def __post_init__(self) -> None:
        validate_weight(self.weight)


class BaseRetriever(ABC):
    config: RetrieverConfig

    @abstractmethod
    async def retrieve(
        self, *, query: str, where: MetadataFilterTreeNode | None = None
    ) -> list[Document]: ...


__all__ = [
    "BaseRetriever",
    "RetrievalResult",
    "RetrieverConfig",
]
