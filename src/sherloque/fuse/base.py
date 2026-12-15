from dataclasses import dataclass
from typing import Protocol

from sherloque.document import Document
from sherloque.utils import validate_weight


@dataclass(frozen=True)
class Ranking:
    """One retriever's results, best first, and their contribution to fusion.

    Sherloque sets source to the retriever's class name.
    """

    documents: list[Document]
    weight: float = 1.0
    source: str | None = None

    def __post_init__(self) -> None:
        validate_weight(self.weight)


class FusionStrategy(Protocol):
    def fuse(self, rankings: list[Ranking]) -> list[Document]:
        """Combine rankings into one ordered list of unique documents."""
        ...
