import math

import httpx

from .base import BaseModelProvider


class OpenAICompatibleModelProvider(BaseModelProvider):
    """Embedding provider for OpenAI and OpenAI-compatible HTTP APIs.

    OpenAI does not expose a reranking endpoint. To satisfy Sherloque's model
    provider interface portably, :meth:`rerank` embeds the query and documents
    and ranks the documents by cosine similarity.
    """

    BASE_URL = "https://api.openai.com/v1"

    def __init__(
        self,
        base_url: str = BASE_URL,
        api_key: str | None = None,
        embed_model: str = "text-embedding-3-small",
        rerank_model: str | None = None,
        timeout: float | httpx.Timeout = 60.0,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.BASE_URL = base_url.rstrip("/")
        self.api_key = api_key
        self.embed_model = embed_model
        self.rerank_model = rerank_model or embed_model
        owns_http_client = http_client is None

        if http_client is None:
            headers = {"Content-Type": "application/json"}
            if api_key is not None:
                headers["Authorization"] = f"Bearer {api_key}"
            http_client = httpx.AsyncClient(
                headers=headers,
                timeout=timeout,
                base_url=self.BASE_URL,
            )

        super().__init__(
            http_client=http_client,
            owns_http_client=owns_http_client,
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
            "encoding_format": "float",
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
        dimensions: int | None = None,
    ) -> list[tuple[int, float]]:
        """Rank documents by cosine similarity to ``query``.

        The returned indexes always refer to the original ``documents`` list.
        A separate ``rerank_model`` can be configured, but it must implement
        the standard embeddings endpoint.
        """
        if not documents or top_n == 0:
            return []
        if top_n is not None and top_n < 0:
            raise ValueError("top_n must be non-negative")

        vectors = await self.embed(
            documents=[query, *documents],
            model=self.rerank_model,
            dimensions=dimensions,
            normalize=True,
        )
        query_vector, *document_vectors = vectors
        results = [
            (index, sum(q * d for q, d in zip(query_vector, document_vector)))
            for index, document_vector in enumerate(document_vectors)
        ]
        results.sort(key=lambda item: item[1], reverse=True)
        return results[:top_n]


__all__ = [
    "OpenAICompatibleModelProvider",
]
