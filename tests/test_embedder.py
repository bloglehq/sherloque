import unittest
from unittest.mock import AsyncMock

from sherloque import default_embedder
from sherloque.embed import BaseEmbedder, Embedder, EmbeddingConfig
from sherloque.model_providers import BaseModelProvider


class EmbeddingConfigTests(unittest.TestCase):
    def test_requires_a_model_and_positive_dimensions(self):
        for model, dim in [(" ", 2), ("custom", 0), ("custom", -1)]:
            with self.subTest(model=model, dim=dim), self.assertRaises(ValueError):
                EmbeddingConfig(model=model, dim=dim, normalize=True)

    def test_accepts_large_dimensions_and_is_immutable(self):
        config = EmbeddingConfig(model="custom", dim=4096, normalize=True)
        self.assertEqual(config.dim, 4096)
        with self.assertRaises(ValueError):
            config.dim = 3

    def test_qwen3_preset_works_with_a_model_alias(self):
        config = EmbeddingConfig.qwen3(model="local-model", dim=1024, normalize=False)
        self.assertEqual(config.model, "local-model")
        self.assertEqual(config.dim, 1024)
        self.assertFalse(config.normalize)
        self.assertEqual(config.query_prefix, EmbeddingConfig.qwen3().query_prefix)
        self.assertEqual(config.document_prefix, "")


class EmbedderTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.provider = AsyncMock(spec=BaseModelProvider)
        self.config = EmbeddingConfig(
            model="Qwen/Qwen3-Embedding-4B", dim=2, normalize=True
        )
        self.embedder = default_embedder(config=self.config, provider=self.provider)

    def test_embedder_creation_requires_keyword_arguments(self):
        for factory in (Embedder, default_embedder):
            with self.subTest(factory=factory), self.assertRaises(TypeError):
                factory(self.config, self.provider)

    def test_base_embedder_requires_both_operations(self):
        class QueryOnly(BaseEmbedder):
            async def embed_query(self, query: str) -> list[float]:
                return [1.0]

        with self.assertRaisesRegex(TypeError, "embed_documents"):
            QueryOnly()

    def test_default_embedder_uses_the_qwen3_preset(self):
        embedder = default_embedder(provider=self.provider)
        self.assertEqual(embedder.config, EmbeddingConfig.qwen3())
        self.assertEqual(embedder.config.model, "qwen/qwen3-embedding-4b")

    async def test_default_embedder_formats_qwen3_queries(self):
        self.assertIsInstance(self.embedder, Embedder)
        self.provider.embed.return_value = [[1.0, 0.0]]

        vector = await self.embedder.embed_query("banana bread")

        self.assertEqual(vector, [1.0, 0.0])
        self.provider.embed.assert_awaited_once_with(
            documents=[
                "Instruct: Given a search query, retrieve relevant documents that "
                "answer the query\nQuery: banana bread"
            ],
            model=self.config.model,
            dimensions=2,
            normalize=True,
        )

    async def test_default_embedder_leaves_other_queries_unmodified(self):
        config = EmbeddingConfig(
            model="openai/text-embedding-3-small", dim=2, normalize=True
        )
        embedder = default_embedder(config=config, provider=self.provider)
        self.provider.embed.return_value = [[1.0, 0.0]]

        await embedder.embed_query("banana bread")

        self.provider.embed.assert_awaited_once_with(
            documents=["banana bread"], model=config.model, dimensions=2, normalize=True
        )

    async def test_configured_prefixes_are_applied_independently(self):
        config = EmbeddingConfig(
            model="custom",
            dim=2,
            normalize=False,
            query_prefix="query: ",
            document_prefix="passage: ",
        )
        embedder = default_embedder(config=config, provider=self.provider)
        self.provider.embed.side_effect = [[[1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]]
        texts = ["banana bread", "apple pie"]

        await embedder.embed_query("banana bread")
        await embedder.embed_documents(texts)

        query, documents = self.provider.embed.await_args_list
        self.assertEqual(query.kwargs["documents"], ["query: banana bread"])
        self.assertEqual(
            documents.kwargs["documents"], ["passage: banana bread", "passage: apple pie"]
        )
        self.assertEqual(texts, ["banana bread", "apple pie"])

    async def test_explicit_empty_prefix_disables_qwen_formatting(self):
        config = EmbeddingConfig(
            model=self.config.model, dim=2, normalize=False, query_prefix=""
        )
        embedder = default_embedder(config=config, provider=self.provider)
        self.provider.embed.return_value = [[3.0, 4.0]]

        vector = await embedder.embed_query("banana bread")

        self.assertEqual(vector, [3.0, 4.0])
        self.provider.embed.assert_awaited_once_with(
            documents=["banana bread"], model=config.model, dimensions=2, normalize=False
        )

    async def test_query_prefix_override_only_affects_one_call(self):
        self.provider.embed.return_value = [[1.0, 0.0]]

        await self.embedder.embed_query("bread", query_prefix="recipe: ")
        await self.embedder.embed_query("bread", query_prefix="")
        await self.embedder.embed_query("bread")

        self.assertEqual(
            [call.kwargs["documents"] for call in self.provider.embed.await_args_list],
            [["recipe: bread"], ["bread"], [self.config.query_prefix + "bread"]],
        )

    async def test_documents_are_embedded_as_one_unmodified_batch(self):
        self.provider.embed.return_value = [[1.0, 0.0], [0.0, 1.0]]

        vectors = await self.embedder.embed_documents(["banana bread", "apple pie"])

        self.assertEqual(vectors, [[1.0, 0.0], [0.0, 1.0]])
        self.provider.embed.assert_awaited_once_with(
            documents=["banana bread", "apple pie"],
            model=self.config.model,
            dimensions=2,
            normalize=True,
        )

    async def test_empty_batch_skips_the_provider(self):
        self.assertEqual(await self.embedder.embed_documents([]), [])
        self.provider.embed.assert_not_awaited()
