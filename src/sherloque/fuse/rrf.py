from collections import defaultdict
from dataclasses import dataclass

from sherloque.document import Document
from sherloque.retrieve import RetrievalResult


@dataclass(frozen=True)
class ReciprocalRankFusion:
    """Sum weight / (k + rank) for each document, with ranks starting at one."""

    k: int = 60

    def __post_init__(self) -> None:
        if type(self.k) is not int or self.k < 0:
            raise ValueError("k must be a non-negative integer")

    def fuse(self, results: list[RetrievalResult]) -> list[Document]:
        scores: dict[str, float] = defaultdict(float)
        docs: dict[str, Document] = {}
        for result in results:
            if result.weight == 0:
                continue
            for rank, doc in enumerate(result.documents, start=1):
                scores[doc.id] += result.weight / (self.k + rank)
                docs[doc.id] = doc

        return [
            docs[doc_id].model_copy(update={"score": scores[doc_id]})
            for doc_id in sorted(scores, key=scores.__getitem__, reverse=True)
        ]
