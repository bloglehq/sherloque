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
        """
        Embeds documents using the Fireworks API.

        `dimensions`, when set, is passed to the API. For Matryoshka (MRL) models
        like qwen3-embedding-8b this truncates the native 4096-dim vector to the
        requested size (e.g. 768) server-side.

        `normalize` L2-normalizes each returned vector (default True); Fireworks
        returns un-normalized vectors, so this is required for cosine consistency
        with how documents were stored.

        Returns one embedding vector per input document, in the same order.
        """
        payload = {
            "model": model or self.embed_model,
            "input": documents,
        }
        if dimensions is not None:
            payload["dimensions"] = dimensions
        if user is not None:
            payload["user"] = user
        response = await self._post("/embeddings", payload)
        data = response.json()["data"]
        vectors = [item["embedding"] for item in data]
        if normalize:
            vectors = [self._l2_normalize(v) for v in vectors]
        return vectors

    async def rerank(
        self,
        *,
        query: str,
        documents: list[str],
        top_n: int | None = None,
    ) -> list[tuple[int, float]]:
        if not documents or top_n == 0:
            return []

        payload = {
            "model": self.rerank_model,
            "query": query,
            "documents": documents,
            "task": self.INSTRUCTION,
            "return_documents": False,
        }
        if top_n is not None:
            payload["top_n"] = top_n

        response = await self._post("/rerank", payload)
        results = [
            (item["index"], item["relevance_score"])
            for item in response.json()["data"]
        ]
        results.sort(key=lambda x: x[1], reverse=True)
        if top_n is not None:
            results = results[:top_n]
        return results


__all__ = [
    "FireworksModelProvider",
]
