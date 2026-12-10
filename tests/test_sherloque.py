import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from sherloque import Sherloque
from sherloque.config import Settings
from sherloque.metadata_filtering import (
    InvalidMetadataFilterError,
    parse_metadata_filter,
)
from sherloque.retrieve import (
    BaseRetriever,
    BM25Retriever,
    BM25RetrieverConfig,
    VectorRetriever,
    VectorRetrieverConfig,
)


def make_retriever() -> MagicMock:
    retriever = MagicMock(spec=BaseRetriever)
    retriever.retrieve = AsyncMock(return_value=[])
    return retriever


class SherloqueWhereTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.retrievers = [make_retriever(), make_retriever()]
        self.sherloque = Sherloque(
            index=MagicMock(), retrievers=self.retrievers, rankers=[]
        )

    async def test_passes_the_parsed_filter_to_every_retriever(self) -> None:
        where = {"$and": [{"lang": "en"}, {"pages": {"$gt": 100}}]}

        await self.sherloque.retrieve(query="q", where=where)

        for retriever in self.retrievers:
            retriever.retrieve.assert_awaited_once_with(
                query="q", where=parse_metadata_filter(where)
            )

    async def test_no_filter_means_none(self) -> None:
        await self.sherloque.retrieve(query="q")

        for retriever in self.retrievers:
            retriever.retrieve.assert_awaited_once_with(query="q", where=None)

    async def test_invalid_filter_fails_before_any_retrieval(self) -> None:
        with self.assertRaises(InvalidMetadataFilterError):
            await self.sherloque.retrieve(query="q", where={"lang": None})

        for retriever in self.retrievers:
            retriever.retrieve.assert_not_awaited()


class SherloqueFromSettingsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        patcher = patch("sherloque.PostgresIndex.initialize", new=AsyncMock())
        self.initialize = patcher.start()
        self.addAsyncCleanup(patcher.stop)

    async def test_wires_one_index_and_provider_through_every_piece(self) -> None:
        engine, models = MagicMock(), MagicMock()

        s = await Sherloque.from_settings(schema="docs", engine=engine, models=models)

        bm25, vector = s.retrievers
        self.assertIsInstance(bm25, BM25Retriever)
        self.assertIsInstance(vector, VectorRetriever)
        self.assertIs(bm25.index, s.index)
        self.assertIs(vector.index, s.index)
        self.assertIs(vector.model_client, models)
        (ranker,) = s.rankers
        self.assertIs(ranker.model_client, models)
        self.assertIs(s.index.engine, engine)
        self.assertEqual(s.index.schema, "docs")
        self.initialize.assert_awaited_once()

    async def test_builds_the_provider_from_settings(self) -> None:
        settings = Settings(
            openrouter_api_key="key",
            openrouter_embed_model="embed-x",
            openrouter_rerank_model="rerank-y",
        )

        s = await Sherloque.from_settings(settings=settings, engine=MagicMock())

        models = s.retrievers[1].model_client
        self.addAsyncCleanup(models.aclose)
        self.assertEqual(models.api_key, "key")
        self.assertEqual(models.embed_model, "embed-x")
        self.assertEqual(models.rerank_model, "rerank-y")

    async def test_configs_override_the_defaults(self) -> None:
        s = await Sherloque.from_settings(
            engine=MagicMock(),
            models=MagicMock(),
            bm25_config=BM25RetrieverConfig(top_k=50),
            vector_config=VectorRetrieverConfig(top_k=30),
        )

        self.assertEqual(s.retrievers[0].config.top_k, 50)
        self.assertEqual(s.retrievers[1].config.top_k, 30)
