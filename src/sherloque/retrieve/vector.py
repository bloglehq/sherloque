from dataclasses import dataclass

from sherloque.context import BuildContext
from sherloque.document import Document
from sherloque.index import PostgresIndex
from sherloque.metadata_filtering import MetadataFilterTreeNode
from sherloque.model_providers import BaseModelProvider

from .base import BaseRetriever, RetrieverConfig

# Qwen3-Embedding is asymmetric via INSTRUCTIONS (not nomic-style prefixes):
# documents are embedded raw, queries are wrapped as
#   `Instruct: {task}\nQuery: {query}`.
QWEN3_QUERY_TASK = (
    "Given a search query, retrieve relevant documents that answer the query"
)


@dataclass
class VectorRetrieverConfig(RetrieverConfig):
    top_k: int = 10

    def build(self, context: BuildContext) -> "VectorRetriever":
        # Reject incompatible indexes before initializing the model provider.
        context.index.config.require_embedding()
        return VectorRetriever(context.index, self, context.model_provider)


class VectorRetriever(BaseRetriever):
    def __init__(
        self,
        index: PostgresIndex,
        config: VectorRetrieverConfig,
        model_client: BaseModelProvider,
    ):
        self.embedding = index.config.require_embedding()
        self.index = index
        self.config = config
        self.model_client = model_client

    async def retrieve(
        self,
        *,
        query: str,
        top_k: int | None = None,
        where: MetadataFilterTreeNode | None = None,
    ) -> list[Document]:
        top_k = self.config.top_k if top_k is None else top_k
        if "qwen3-embedding" in self.embedding.model.lower():
            query = f"Instruct: {QWEN3_QUERY_TASK}\nQuery: {query}"
        embeddings = await self.model_client.embed(
            documents=[query],
            model=self.embedding.model,
            dimensions=self.embedding.dim,
            normalize=self.embedding.normalize,
        )
        query_embedding = embeddings[0]
        return await self.index.retrieve_vector(
            query_embedding=query_embedding, top_k=top_k, where=where
        )


__all__ = [
    "VectorRetriever",
    "VectorRetrieverConfig",
]
