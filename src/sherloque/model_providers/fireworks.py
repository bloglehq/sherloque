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
        return await self._post_embeddings(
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
        token_false_id: int = 2753,
        token_true_id: int = 9454,
    ) -> list[tuple[int, float]]:
        """Rerank with the Qwen3 model's probabilities for the two selected tokens."""
        if not documents or top_n == 0:
            return []
        if top_n is not None and top_n < 0:
            raise ValueError("top_n must be non-negative")

        prompts = [
            f"<Instruct>: {self.INSTRUCTION}\n<Query>: {query}\n<Document>: {doc}"
            for doc in documents
        ]
        payload = {
            "model": self.rerank_model,
            "input": prompts,
            "return_logits": [token_false_id, token_true_id],
            "normalize": True,  # Applies softmax to the selected logits
        }
        probabilities = await self._post_embeddings(
            payload, dimensions=None, normalize=False
        )
        results = [(i, yes) for i, (_, yes) in enumerate(probabilities)]
        results.sort(key=lambda item: item[1], reverse=True)
        return results[:top_n]


__all__ = [
    "FireworksModelProvider",
]
