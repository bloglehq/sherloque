from typing import Protocol

from sherloque.document import Document
from sherloque.retrieve import RetrievalResult


class FusionStrategy(Protocol):
    def fuse(self, results: list[RetrievalResult]) -> list[Document]:
        """Combine retriever results into one ordered list of unique documents."""
        ...
