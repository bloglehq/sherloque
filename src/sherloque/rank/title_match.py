import re

from sherloque.context import BuildContext
from sherloque.document import Document

from .base import BaseReranker, RerankerConfig


class TitleMatchRerankerConfig(RerankerConfig):
    def build(self, context: BuildContext) -> "TitleMatchReranker":
        return TitleMatchReranker()


class TitleMatchReranker(BaseReranker):
    """Put titles containing the query phrase first, ignoring case and whitespace variation.

    Preserve incoming scores and the relative order within each group.
    """

    async def rank(
        self, *, query: str, candidates: list[Document], top_k: int
    ) -> list[Document]:
        words = query.split()
        if not words or not candidates:
            return candidates[:top_k]

        phrase = r"\s+".join(re.escape(word) for word in words)
        pattern = re.compile(rf"(?<!\w){phrase}(?!\w)", re.IGNORECASE)
        matches, others = [], []
        for doc in candidates:
            if pattern.search(doc.title or ""):
                matches.append(doc)
            else:
                others.append(doc)
        return (matches + others)[:top_k]


__all__ = ["TitleMatchReranker", "TitleMatchRerankerConfig"]
