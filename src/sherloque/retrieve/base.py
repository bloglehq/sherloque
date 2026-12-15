from abc import ABC, abstractmethod
from dataclasses import dataclass

from sherloque.context import BuildContext
from sherloque.document import Document
from sherloque.metadata_filtering import MetadataFilterTreeNode
from sherloque.utils import validate_weight


@dataclass
class RetrieverConfig(ABC):
    """Build a retriever with a relative fusion weight. Zero disables it."""

    weight: float = 1.0

    def __post_init__(self) -> None:
        validate_weight(self.weight)

    @abstractmethod
    def build(self, context: BuildContext) -> "BaseRetriever": ...


class BaseRetriever(ABC):
    config: RetrieverConfig

    @abstractmethod
    async def retrieve(
        self, *, query: str, where: MetadataFilterTreeNode | None = None
    ) -> list[Document]: ...


__all__ = [
    "BaseRetriever",
    "RetrieverConfig",
]
