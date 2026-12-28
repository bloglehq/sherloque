from sherloque.document import Document
from sherloque.embed import BaseEmbedder
from sherloque.index import PostgresIndex
from sherloque.metadata_filtering import MetadataFilterTreeNode

from .base import BaseRetriever, RetrieverConfig


class VectorRetriever(BaseRetriever):
    def __init__(
        self,
        index: PostgresIndex,
        config: RetrieverConfig,
        embedder: BaseEmbedder,
    ):
        if index.config.require_embedding() != embedder.config:
            raise ValueError("Embedder configuration does not match the index")
        self.index = index
        self.config = config
        self.embedder = embedder

    async def retrieve(
        self,
        *,
        query: str,
        query_prefix: str | None = None,
        top_k: int | None = None,
        where: MetadataFilterTreeNode | None = None,
    ) -> list[Document]:
        top_k = self.config.top_k if top_k is None else top_k
        if query_prefix is None:
            query_embedding = await self.embedder.embed_query(query)
        else:
            query_embedding = await self.embedder.embed_query(
                query, query_prefix=query_prefix
            )
        return await self.index.retrieve_vector(
            query_embedding=query_embedding, top_k=top_k, where=where
        )


__all__ = ["VectorRetriever"]
