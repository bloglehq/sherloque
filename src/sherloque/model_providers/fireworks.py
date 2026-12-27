import math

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
        if not documents:
            return []

        payload = {
            "model": model or self.embed_model,
            "input": documents,
        }
        if dimensions is not None:
            if type(dimensions) is not int or dimensions <= 0:
                raise ValueError("dimensions must be a positive integer")
            payload["dimensions"] = dimensions
        if user is not None:
            payload["user"] = user

        response = await self._post("/embeddings", payload)
        try:
            data = response.json()["data"]
            indexed = {item["index"]: item["embedding"] for item in data}
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid embeddings response") from exc

        count = len(documents)
        if (
            len(data) != count
            or len(indexed) != count
            or any(type(i) is not int or not 0 <= i < count for i in indexed)
        ):
            raise ValueError("Embedding response indexes do not match inputs")

        vectors = []
        for i in range(count):
            vector = indexed[i]
            if not isinstance(vector, list) or not vector:
                raise ValueError("Expected a non-empty embedding vector")
            if dimensions is None:
                dimensions = len(vector)
            if len(vector) != dimensions:
                raise ValueError("Embedding response has unexpected dimensions")
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in vector):
                raise ValueError("Embedding values must be finite numbers")
            vectors.append(self._l2_normalize(vector) if normalize else vector)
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
        if top_n is not None and top_n < 0:
            raise ValueError("top_n must be non-negative")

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
        try:
            items = response.json()["data"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid rerank response") from exc
        if not isinstance(items, list):
            raise ValueError("Invalid rerank response")

        scores = {}
        for item in items:
            if not isinstance(item, dict):
                raise ValueError("Invalid rerank response")
            index = item.get("index")
            score = item.get("relevance_score")
            if type(index) is not int or not 0 <= index < len(documents):
                raise ValueError("Rerank response contains an invalid index")
            if index in scores:
                raise ValueError("Rerank response contains duplicate indexes")
            if type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError("Rerank response contains an invalid score")
            scores[index] = float(score)

        return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_n]


__all__ = [
    "FireworksModelProvider",
]
