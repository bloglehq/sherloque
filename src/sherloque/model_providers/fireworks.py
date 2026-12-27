import httpx

from .base import BaseModelProvider


class FireworksModelProvider(BaseModelProvider):
    BASE_URL = "https://api.fireworks.ai/inference/v1"
    INSTRUCTION = (
        "Given a search query, retrieve relevant documents that answer the query"
    )

    def __init__(
        self,
        base_url: str = BASE_URL,
        api_key: str | None = None,
        rerank_model: str = "fireworks/qwen3-reranker-8b",
        embed_model: str = "fireworks/qwen3-embedding-8b",
    ):
        self.BASE_URL = base_url
        self.api_key = api_key
        self.rerank_model = rerank_model
        self.embed_model = embed_model
        super().__init__(
            http_client=httpx.AsyncClient(
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                timeout=60.0,
                base_url=self.BASE_URL,
            )
        )

    async def embed(
        self,
        *,
        documents: list[str],
        model: str | None = None,
        dimensions: int | None = None,
        normalize: bool = True,
        user: str | None = None,
    ) -> list[list[float]]:
        return await self._post_embed(
            {
                "model": model or self.embed_model,
                "input": documents,
            },
            dimensions=dimensions,
            normalize=normalize,
            user=user,
        )

    async def rerank(
        self,
        *,
        query: str,
        documents: list[str],
        top_n: int | None = None,
    ) -> list[tuple[int, float]]:
        return await self._post_rerank(
            {
                "model": self.rerank_model,
                "query": query,
                "documents": documents,
                "task": self.INSTRUCTION,
                "return_documents": False,
            },
            results_key="data",
            top_n=top_n,
        )


__all__ = [
    "FireworksModelProvider",
]
