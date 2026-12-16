from abc import ABC, abstractmethod

from sherloque.document import Document


class BaseReranker(ABC):
    @abstractmethod
    async def rank(
        self, *, query: str, candidates: list[Document], top_k: int
    ) -> list[Document]: ...


__all__ = ["BaseReranker"]
