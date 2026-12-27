import httpx

from .base import BaseModelProvider


class OpenRouterModelProvider(BaseModelProvider):
    """Native OpenRouter embeddings and reranking API client."""

    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        embed_model: str = "openai/text-embedding-3-small",
        rerank_model: str = "cohere/rerank-v3.5",
        base_url: str = BASE_URL,
        timeout: float | httpx.Timeout = 60.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key
        self.embed_model = embed_model
        self.rerank_model = rerank_model
        owns_http_client = http_client is None

        if http_client is None:
            headers = {"Content-Type": "application/json"}
            if api_key is not None:
                headers["Authorization"] = f"Bearer {api_key}"
            http_client = httpx.AsyncClient(
                headers=headers,
                timeout=timeout,
                base_url=base_url.rstrip("/"),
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
        encoding_format: str = "float",
    ) -> list[list[float]]:
        if encoding_format != "float":
            raise ValueError(
                "Sherloque's numeric embedding interface requires float encoding"
            )
        return await self._post_embed(
            {
                "model": model or self.embed_model,
                "input": documents,
                "encoding_format": "float",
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
            },
            results_key="results",
            top_n=top_n,
        )


__all__ = ["OpenRouterModelProvider"]
