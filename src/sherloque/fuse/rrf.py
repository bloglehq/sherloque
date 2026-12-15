from collections import defaultdict
from dataclasses import dataclass

from sherloque.document import Document

from .base import Ranking


@dataclass(frozen=True)
class ReciprocalRankFusion:
    """Sum weight / (k + rank) for each document, with ranks starting at one."""

    k: int = 60

    def __post_init__(self) -> None:
        if type(self.k) is not int or self.k < 0:
            raise ValueError("k must be a non-negative integer")

    def fuse(self, rankings: list[Ranking]) -> list[Document]:
        scores: dict[str, float] = defaultdict(float)
        docs: dict[str, Document] = {}
        for ranking in rankings:
            if ranking.weight == 0:
                continue
            for rank, doc in enumerate(ranking.documents, start=1):
                scores[doc.id] += ranking.weight / (self.k + rank)
                docs[doc.id] = doc

        return [
            docs[doc_id].model_copy(update={"score": scores[doc_id]})
            for doc_id in sorted(scores, key=scores.__getitem__, reverse=True)
        ]
