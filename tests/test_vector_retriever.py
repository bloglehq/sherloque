import math
import unittest
from unittest.mock import AsyncMock, MagicMock

from sqlalchemy import text

from sherloque.document import Document
from sherloque.embed import BaseEmbedder, Embedder, EmbeddingConfig
from sherloque.index import IndexConfig, PostgresIndex
from sherloque.retrieve import RetrieverConfig, VectorRetriever
from tests.database import EMBED_DIM, HYBRID, DatabaseTestCase


class VectorRetrieverUnitTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.index = MagicMock(spec=PostgresIndex, config=HYBRID)
        self.embedder = MagicMock(spec=BaseEmbedder, config=HYBRID.require_embedding())
        self.vector = [1.0] + [0.0] * (EMBED_DIM - 1)
        self.embedder.embed_query.return_value = self.vector

    def test_lexical_index_rejected_before_embedding(self):
        self.index.config = IndexConfig()
        with self.assertRaisesRegex(ValueError, "embeddings enabled"):
            VectorRetriever(self.index, RetrieverConfig(), self.embedder)
        self.embedder.embed_query.assert_not_awaited()

    def test_rejects_incompatible_embedder_before_embedding(self):
        for field, value in (
            ("model", "other"),
            ("dim", 2),
            ("normalize", False),
            ("document_prefix", "passage: "),
        ):
            with self.subTest(field=field):
                self.embedder.config = HYBRID.require_embedding().model_copy(
                    update={field: value}
                )
                with self.assertRaisesRegex(ValueError, "does not match the index"):
                    VectorRetriever(self.index, RetrieverConfig(), self.embedder)
        self.embedder.embed_query.assert_not_awaited()

    async def test_uses_custom_index_settings(self):
        config = IndexConfig(
            embedding=EmbeddingConfig(model="custom", dim=2, normalize=False)
        )
        index = AsyncMock(config=config)
        model = AsyncMock()
        model.embed.return_value = [[1, 0]]
        embedder = Embedder(config=config.require_embedding(), provider=model)
        await VectorRetriever(index, RetrieverConfig(), embedder).retrieve(query="raw")
        model.embed.assert_awaited_once_with(
            documents=["raw"], model="custom", dimensions=2, normalize=False
        )

    async def test_passes_the_original_query_to_the_embedder(self) -> None:
        retriever = VectorRetriever(self.index, RetrieverConfig(), self.embedder)

        await retriever.retrieve(query="banana bread")

        self.embedder.embed_query.assert_awaited_once_with("banana bread")
        self.index.retrieve_vector.assert_awaited_once_with(
            query_embedding=self.vector, top_k=10, where=None
        )

    async def test_query_prefix_override_keeps_the_index_config(self) -> None:
        retriever = VectorRetriever(self.index, RetrieverConfig(), self.embedder)

        await retriever.retrieve(query="banana bread", query_prefix="")

        self.embedder.embed_query.assert_awaited_once_with("banana bread", query_prefix="")
        self.assertIs(self.embedder.config, self.index.config.embedding)

    async def test_custom_embedder_needs_no_provider(self) -> None:
        class LocalEmbedder(BaseEmbedder):
            config = HYBRID.require_embedding()

            def __init__(self, vectors: dict[str, list[float]]):
                self.vectors = vectors

            async def embed_query(self, query: str) -> list[float]:
                return self.vectors[query.lower()]

            async def embed_documents(self, documents: list[str]) -> list[list[float]]:
                return [self.vectors[text] for text in documents]

        embedder = LocalEmbedder({"banana bread": self.vector})
        retriever = VectorRetriever(self.index, RetrieverConfig(), embedder)

        await retriever.retrieve(query="Banana Bread")

        self.assertEqual(await embedder.embed_documents(["banana bread"]), [self.vector])
        self.index.retrieve_vector.assert_awaited_once_with(
            query_embedding=self.vector, top_k=10, where=None
        )

    async def test_preserves_zero_limit_override(self) -> None:
        self.index.retrieve_vector.return_value = []
        retriever = VectorRetriever(self.index, RetrieverConfig(), self.embedder)

        self.assertEqual(await retriever.retrieve(query="anything", top_k=0), [])

        self.assertEqual(self.index.retrieve_vector.await_args.kwargs["top_k"], 0)

    async def test_preserves_documents_scores_and_order_from_the_index(self) -> None:
        documents = [
            Document(id="closest", text="Closest document", score=1.0),
            Document(
                id="related", title="Related", text="Related document", score=0.75
            ),
            Document(
                id="unrelated", title="Unrelated", text="Unrelated document", score=0.0
            ),
            Document(
                id="opposite", title="Opposite", text="Opposite document", score=-1.0
            ),
        ]
        self.index.retrieve_vector.return_value = documents
        retriever = VectorRetriever(self.index, RetrieverConfig(), self.embedder)

        results = await retriever.retrieve(query="anything")

        self.assertEqual(results, documents)
        self.assertEqual([result.score for result in results], [1.0, 0.75, 0.0, -1.0])
        self.assertIsNone(results[0].title)


class VectorRetrieverIntegrationTests(DatabaseTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        root_half = math.sqrt(0.5)
        self.query_vector = [1.0] + [0.0] * (EMBED_DIM - 1)
        provider = MagicMock(embed=AsyncMock(return_value=[self.query_vector]))
        embedder = Embedder(
            config=self.index.config.require_embedding(), provider=provider
        )
        self.retriever = VectorRetriever(self.index, RetrieverConfig(), embedder)
        documents = [
            ("Closest", self.query_vector),
            ("Unrelated", [0.0, 1.0] + [0.0] * (EMBED_DIM - 2)),
            ("Related", [root_half, root_half] + [0.0] * (EMBED_DIM - 2)),
        ]
        async with self.engine.begin() as connection:
            for title, embedding in documents:
                await connection.execute(
                    text(
                        """
                        INSERT INTO document (id, title, full_text, len, embedding)
                        VALUES (:id, :title, :title, 1, :embedding)
                        """
                    ),
                    {"id": f"doc/{title}", "title": title, "embedding": embedding},
                )

    async def test_orders_documents_by_cosine_similarity(self) -> None:
        results = await self.retriever.retrieve(query="anything", top_k=2)

        self.assertEqual(
            [result.title for result in results],
            ["Closest", "Related"],
        )
        self.assertAlmostEqual(results[0].score, 1.0)
        self.assertAlmostEqual(results[1].score, math.sqrt(0.5), places=6)
        self.assertGreater(results[0].score, results[1].score)

        rows = await self.index.retrieve_vector(self.query_vector, top_k=3)
        self.assertEqual(
            [row.title for row in rows], ["Closest", "Related", "Unrelated"]
        )
        for row, expected in zip(rows, (1.0, math.sqrt(0.5), 0.0), strict=True):
            self.assertIsInstance(row, Document)
            self.assertAlmostEqual(row.score, expected, places=6)

    async def test_returns_none_title_for_an_untitled_document(self) -> None:
        async with self.engine.begin() as connection:
            await connection.execute(
                text(
                    """
                    INSERT INTO document (id, full_text, len, embedding)
                    VALUES ('untitled', 'Untitled', 1, :embedding)
                    """
                ),
                {"embedding": self.query_vector},
            )
        results = await self.retriever.retrieve(query="anything", top_k=4)

        untitled = next(result for result in results if result.text == "Untitled")
        self.assertIsNone(untitled.title)

    async def test_excludes_documents_without_embeddings(self) -> None:
        async with self.engine.begin() as connection:
            await connection.execute(
                text(
                    "INSERT INTO document (id, title, full_text, len) VALUES ('unembedded', 'Title', 'Not embedded', 2)"
                )
            )
        results = await self.retriever.retrieve(query="anything")

        self.assertEqual(len(results), 3)
        self.assertTrue(all(result.score is not None for result in results))
        self.assertEqual(await self.retriever.retrieve(query="anything", top_k=0), [])
