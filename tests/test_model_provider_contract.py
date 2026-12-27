import json
import unittest
from unittest.mock import patch

import httpx

from sherloque.model_providers import (
    BaseModelProvider,
    FireworksModelProvider,
    OpenAICompatibleModelProvider,
    OpenRouterModelProvider,
)


def mock_transport() -> httpx.MockTransport:
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith("/rerank"):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"index": 1, "relevance_score": 0.2},
                        {"index": 0, "relevance_score": 0.9},
                    ]
                },
            )
        if "return_logits" in body:
            data = [
                {"index": 0, "embedding": [0.1, 0.9]},
                {"index": 1, "embedding": [0.8, 0.2]},
            ]
        else:
            vectors = {
                "query": [1.0, 0.0],
                "best": [1.0, 0.0],
                "worst": [-1.0, 0.0],
                "one": [3.0, 4.0],
                "two": [4.0, 3.0],
            }
            data = [
                {"index": index, "embedding": vectors[text]}
                for index, text in enumerate(body["input"])
            ]
        return httpx.Response(200, json={"data": data[::-1]})

    return httpx.MockTransport(handler)


class ModelProviderContract:
    provider: BaseModelProvider

    async def test_embed_contract(self) -> None:
        vectors = await self.provider.embed(documents=["one", "two"])

        self.assertEqual(vectors, [[0.6, 0.8], [0.8, 0.6]])

    async def test_embed_uses_explicit_model_and_can_return_raw_vectors(self) -> None:
        with patch.object(self.provider, "_post", wraps=self.provider._post) as post:
            vectors = await self.provider.embed(
                documents=["one", "two"], model="custom", dimensions=2, normalize=False
            )

        payload = post.await_args.args[1]
        self.assertEqual(payload["model"], "custom")
        self.assertEqual(payload["dimensions"], 2)
        self.assertEqual(vectors, [[3.0, 4.0], [4.0, 3.0]])

    async def test_invalid_options_fail_before_request(self) -> None:
        with patch.object(self.provider, "_post") as post:
            with self.assertRaises(TypeError):
                await self.provider.embed(documents=["one"], unknown_option=True)
            with self.assertRaises(TypeError):
                await self.provider.rerank(query="query", documents=["one"], top_k=1)
            with self.assertRaisesRegex(ValueError, "dimensions"):
                await self.provider.embed(documents=["one"], dimensions=0)
            with self.assertRaisesRegex(ValueError, "top_n"):
                await self.provider.rerank(query="query", documents=["one"], top_n=-1)
            post.assert_not_awaited()

    async def test_empty_batches_skip_the_provider_request(self) -> None:
        with patch.object(self.provider, "_post") as post:
            self.assertEqual(await self.provider.embed(documents=[]), [])
            self.assertEqual(await self.provider.rerank(query="query", documents=[]), [])
            self.assertEqual(
                await self.provider.rerank(query="query", documents=["one"], top_n=0), []
            )
            post.assert_not_awaited()

    async def test_bad_embedding_batches_are_rejected(self) -> None:
        first = {"index": 0, "embedding": [1, 2]}
        batches = {
            "missing result": [first],
            "duplicate index": [first, first],
            "out of range": [first, {"index": 2, "embedding": [3, 4]}],
            "wrong dimensions": [first, {"index": 1, "embedding": [3]}],
            "invalid value": [first, {"index": 1, "embedding": [3, None]}],
        }
        for case, data in batches.items():
            response = httpx.Response(200, json={"data": data})
            with (
                self.subTest(case=case),
                patch.object(self.provider, "_post", return_value=response),
                self.assertRaises(ValueError),
            ):
                await self.provider.embed(documents=["one", "two"], dimensions=2)

    async def test_requested_dimension_is_enforced_even_for_a_single_vector(self):
        with self.assertRaisesRegex(ValueError, "dimensions"):
            await self.provider.embed(documents=["one"], dimensions=3)

    async def test_rerank_contract(self) -> None:
        results = await self.provider.rerank(
            query="query",
            documents=["best", "worst"],
            top_n=1,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0], 0)
        self.assertIsInstance(results[0][1], float)


class OpenRouterContractTests(ModelProviderContract, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        client = httpx.AsyncClient(
            base_url="https://openrouter.test/v1", transport=mock_transport()
        )
        self.addAsyncCleanup(client.aclose)
        self.provider = OpenRouterModelProvider(http_client=client)


class OpenAICompatibleContractTests(
    ModelProviderContract,
    unittest.IsolatedAsyncioTestCase,
):
    async def asyncSetUp(self) -> None:
        self.client = httpx.AsyncClient(
            base_url="https://compatible.test/v1",
            transport=mock_transport(),
        )
        self.provider = OpenAICompatibleModelProvider(
            base_url="https://compatible.test/v1",
            http_client=self.client,
        )

    async def asyncTearDown(self) -> None:
        await self.client.aclose()


class FireworksContractTests(
    ModelProviderContract,
    unittest.IsolatedAsyncioTestCase,
):
    async def asyncSetUp(self) -> None:
        self.provider = FireworksModelProvider(
            base_url="https://fireworks.test/v1",
            api_key="secret",
        )
        await self.provider.http_client.aclose()
        self.provider.http_client = httpx.AsyncClient(
            base_url="https://fireworks.test/v1",
            transport=mock_transport(),
        )

    async def asyncTearDown(self) -> None:
        await self.provider.aclose()
