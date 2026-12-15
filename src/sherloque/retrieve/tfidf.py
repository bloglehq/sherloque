from dataclasses import dataclass

from sherloque.context import BuildContext
from sherloque.document import Document
from sherloque.index import PostgresIndex
from sherloque.metadata_filtering import MetadataFilterTreeNode
from sherloque.utils import preprocess_text

from .base import BaseRetriever, RetrieverConfig


@dataclass
class TFIDFRetrieverConfig(RetrieverConfig):
    top_k: int = 10

    def build(self, context: BuildContext) -> "TFIDFRetriever":
        return TFIDFRetriever(context.index, self)


class TFIDFRetriever(BaseRetriever):
    """TF-IDF cosine retrieval over the existing lexical index."""

    def __init__(self, index: PostgresIndex, config: TFIDFRetrieverConfig):
        self.index = index
        self.config = config

    async def retrieve(
        self,
        *,
        query: str,
        top_k: int | None = None,
        where: MetadataFilterTreeNode | None = None,
    ) -> list[Document]:
        top_k = self.config.top_k if top_k is None else top_k

        return await self.index.retrieve_tfidf(
            tokens=preprocess_text(query), top_k=top_k, where=where
        )


__all__ = [
    "TFIDFRetriever",
    "TFIDFRetrieverConfig",
]
