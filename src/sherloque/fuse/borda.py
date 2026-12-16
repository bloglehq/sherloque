from collections import defaultdict

from sherloque.document import Document
from sherloque.retrieve import RetrievalResult


class BordaCountFusion:
    """Award N to 1 points in each N-document ranking, scaled by its weight.

    Missing documents receive zero points. Longer lists award more points.
    """

    def fuse(self, results: list[RetrievalResult]) -> list[Document]:
        scores: dict[str, float] = defaultdict(float)
        docs: dict[str, Document] = {}
        for result in results:
            if result.weight == 0:
                continue
            size = len(result.documents)
            for position, doc in enumerate(result.documents):
                scores[doc.id] += result.weight * (size - position)
                docs[doc.id] = doc

        return [
            docs[doc_id].model_copy(update={"score": scores[doc_id]})
            for doc_id in sorted(scores, key=scores.__getitem__, reverse=True)
        ]
