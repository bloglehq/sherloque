import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Self

import httpx

from ._retry import with_retry


class BaseModelProvider(ABC):
    def __init__(
        self,
        http_client: httpx.AsyncClient,
        *,
        owns_http_client: bool = True,
    ):
        self.http_client = http_client
        self._owns_http_client = owns_http_client

    @staticmethod
    def _l2_normalize(vector: Sequence[float]) -> list[float]:
        """Return a unit-length copy of ``vector``."""
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return list(vector)
        return [value / norm for value in vector]

    @with_retry(max_retries=3, delay=0.1)
    async def _post(self, url: str, payload: dict) -> httpx.Response:
        response = await self.http_client.post(url, json=payload)
        response.raise_for_status()
        return response

    async def _post_embed(
        self,
        payload: dict,
        *,
        dimensions: int | None,
        normalize: bool,
        user: str | None = None,
    ) -> list[list[float]]:
        """Send an OpenAI-compatible batch and restore its original input order."""
        count = len(payload["input"])
        if not count:
            return []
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

    async def _post_rerank(
        self,
        payload: dict,
        *,
        results_key: str,
        top_n: int | None,
    ) -> list[tuple[int, float]]:
        """Return relevance scores paired with the original document indexes."""
        count = len(payload["documents"])
        if not count or top_n == 0:
            return []
        if top_n is not None:
            if top_n < 0:
                raise ValueError("top_n must be non-negative")
            payload["top_n"] = top_n

        response = await self._post("/rerank", payload)
        try:
            items = response.json()[results_key]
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
            if type(index) is not int or not 0 <= index < count:
                raise ValueError("Rerank response contains an invalid index")
            if index in scores:
                raise ValueError("Rerank response contains duplicate indexes")
            if type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError("Rerank response contains an invalid score")
            scores[index] = float(score)

        return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_n]

    async def aclose(self) -> None:
        """Close the HTTP client when it is owned by this provider."""
        if self._owns_http_client:
            await self.http_client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    @abstractmethod
    async def embed(
        self,
        *,
        documents: list[str],
        model: str | None = None,
        dimensions: int | None = None,
        normalize: bool = True,
        user: str | None = None,
    ) -> list[list[float]]:
        """Return one vector per input, in order, using the requested model and width."""

    @abstractmethod
    async def rerank(
        self,
        *,
        query: str,
        documents: list[str],
        top_n: int | None = None,
    ) -> list[tuple[int, float]]:
        """Return original document indexes and scores in descending score order."""


__all__ = [
    "BaseModelProvider",
]
