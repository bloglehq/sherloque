import json
import unittest
from unittest.mock import patch

import httpx

from sherloque.model_providers import FireworksModelProvider


class FireworksModelProviderTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.requests = []

        async def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            if request.url.path == "/v1/rerank":
                data = [
                    {"index": 2, "relevance_score": 0.7},
                    {"index": 0, "relevance_score": 0.9},
                    {"index": 1, "relevance_score": 0.2},
                ]
            else:
                data = [
                    {"index": 0, "embedding": [3.0, 4.0]},
                    {"index": 1, "embedding": [0.0, 0.0]},
                ]
            return httpx.Response(200, json={"data": data})

        self.provider = FireworksModelProvider(
            base_url="https://fireworks.test/v1",
            api_key="secret",
        )
        await self.provider.http_client.aclose()
        self.provider.http_client = httpx.AsyncClient(
            base_url="https://fireworks.test/v1",
            headers={"Authorization": "Bearer secret"},
            transport=httpx.MockTransport(handler),
        )

    async def asyncTearDown(self) -> None:
        await self.provider.aclose()

    async def test_embed_sends_payload_and_normalizes_vectors(self) -> None:
        vectors = await self.provider.embed(
            documents=["one", "two"],
            dimensions=2,
            user="test-user",
        )

        body = json.loads(self.requests[0].content)
        self.assertEqual(
            body,
            {
                "model": "fireworks/qwen3-embedding-8b",
                "input": ["one", "two"],
                "dimensions": 2,
                "user": "test-user",
            },
        )
        self.assertEqual(vectors, [[0.6, 0.8], [0.0, 0.0]])
        self.assertEqual(self.requests[0].headers["authorization"], "Bearer secret")

    async def test_rerank_uses_native_endpoint_and_returns_top_results(self) -> None:
        results = await self.provider.rerank(
            query="query",
            documents=["one", "two", "three"],
            top_n=2,
        )

        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.requests[0].url.path, "/v1/rerank")
        self.assertEqual(
            json.loads(self.requests[0].content),
            {
                "model": "fireworks/qwen3-reranker-8b",
                "query": "query",
                "documents": ["one", "two", "three"],
                "task": self.provider.INSTRUCTION,
                "return_documents": False,
                "top_n": 2,
            },
        )
        self.assertEqual(results, [(0, 0.9), (2, 0.7)])

    async def test_rerank_omits_top_n_by_default(self) -> None:
        results = await self.provider.rerank(
            query="query", documents=["one", "two", "three"]
        )

        self.assertNotIn("top_n", json.loads(self.requests[0].content))
        self.assertEqual(results, [(0, 0.9), (2, 0.7), (1, 0.2)])

    async def test_rerank_rejects_invalid_results(self) -> None:
        first = {"index": 0, "relevance_score": 0.9}
        for body in (
            {"error": "unavailable"},
            {"data": {}},
            {"data": [first, first]},
            {"data": [{"index": 1, "relevance_score": 0.2}]},
            {"data": [{"index": 0.5, "relevance_score": 0.2}]},
            {"data": [{"index": 0, "relevance_score": None}]},
        ):
            response = httpx.Response(200, json=body)
            with (
                self.subTest(body=body),
                patch.object(self.provider, "_post", return_value=response),
                self.assertRaises(ValueError),
            ):
                await self.provider.rerank(query="query", documents=["one"])
