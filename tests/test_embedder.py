import unittest
from unittest.mock import AsyncMock

from sherloque import default_embedder
from sherloque.embed import Embedder, EmbeddingConfig, QwenEmbedder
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


class EmbedderTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.provider = AsyncMock(spec=BaseModelProvider)
        self.config = EmbeddingConfig(model="Qwen/Qwen3-Embedding-4B", dim=2, normalize=True)
        self.embedder = QwenEmbedder(config=self.config, provider=self.provider)

    def test_default_embedder_uses_qwen_regardless_of_model_name(self):
        config = EmbeddingConfig(model="custom", dim=2, normalize=False)
        embedder = default_embedder(config, self.provider)

        self.assertIsInstance(embedder, QwenEmbedder)
        self.assertIs(embedder.config, config)
        self.assertIs(embedder.provider, self.provider)

    async def test_qwen_query_gets_a_retrieval_instruction_and_one_vector(self):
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

    async def test_qwen_instruction_is_scoped_to_each_embedder(self):
        self.provider.embed.return_value = [[1.0, 0.0]]
        custom = QwenEmbedder(self.config, self.provider, instruction="Find matching recipes")

        await custom.embed_query("banana bread")
        await self.embedder.embed_query("banana bread")

        self.assertEqual(
            [call.kwargs["documents"] for call in self.provider.embed.await_args_list],
            [
                ["Instruct: Find matching recipes\nQuery: banana bread"],
                [f"Instruct: {QwenEmbedder.DEFAULT_INSTRUCTION}\nQuery: banana bread"],
            ],
        )

    async def test_empty_instruction_skips_qwen_formatting(self):
        self.provider.embed.return_value = [[1.0, 0.0]]
        embedder = QwenEmbedder(self.config, self.provider, instruction="")

        await embedder.embed_query("banana bread")

        self.assertEqual(self.provider.embed.await_args.kwargs["documents"], ["banana bread"])

    async def test_qwen_documents_are_embedded_as_one_unmodified_batch(self):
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

    async def test_plain_embedder_passes_the_original_query(self):
        config = EmbeddingConfig(model="custom", dim=2, normalize=False)
        embedder = Embedder(config=config, provider=self.provider)
        self.provider.embed.return_value = [[3.0, 4.0]]

        vector = await embedder.embed_query("banana bread")
        self.assertEqual(vector, [3.0, 4.0])
        self.provider.embed.assert_awaited_once_with(
            documents=["banana bread"], model="custom", dimensions=2, normalize=False
        )
