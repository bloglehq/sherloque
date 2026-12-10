from abc import ABC, abstractmethod
from collections import defaultdict

from sherloque.document import Document
from sherloque.metadata_filtering import MetadataFilterTreeNode


class BaseRetriever(ABC):
    @abstractmethod
    async def retrieve(
        self, *, query: str, where: MetadataFilterTreeNode | None = None
    ) -> list[Document]: ...


def reciprocal_rank_fusion(
    retrievers_results: list[list[Document]],
    k: int = 60,
) -> list[Document]:
    scores: dict[str, float] = defaultdict(float)
    docs: dict[str, Document] = {}

    for results in retrievers_results:
        for rank, result in enumerate(results, start=1):
            scores[result.id] += 1 / (k + rank)
            docs[result.id] = result

    # model_copy keeps every other field (title, text, metadata, ...).
    fused = [
        docs[doc_id].model_copy(update={"score": score})
        for doc_id, score in scores.items()
    ]
    return sorted(fused, key=lambda o: o.score, reverse=True)  # ty: ignore


__all__ = [
    "BaseRetriever",
    "reciprocal_rank_fusion",
]
