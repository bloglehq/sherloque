from abc import ABC, abstractmethod

from sherloque.context import BuildContext
from sherloque.document import Document


class BaseReranker(ABC):
    @abstractmethod
    async def rank(
        self, *, query: str, candidates: list[Document], top_k: int
    ) -> list[Document]: ...


class RerankerConfig(ABC):
    @abstractmethod
    def build(self, context: BuildContext) -> BaseReranker: ...


__all__ = ["BaseReranker", "RerankerConfig"]
