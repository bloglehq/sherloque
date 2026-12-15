import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from sherloque import BuildContext, IndexConfig, Sherloque
from sherloque.config import Settings
from sherloque.document import Document
from sherloque.fuse import BordaCountFusion, Ranking, ReciprocalRankFusion
from sherloque.metadata_filtering import (
    InvalidMetadataFilterError,
    parse_metadata_filter,
)
from sherloque.rank import CrossEncoderRerankerConfig, TitleMatchRerankerConfig
from sherloque.retrieve import (
    BaseRetriever,
    BM25Retriever,
    BM25RetrieverConfig,
    RetrieverConfig,
    TFIDFRetriever,
    TFIDFRetrieverConfig,
    VectorRetriever,
    VectorRetrieverConfig,
)
from tests.database import HYBRID


def make_retriever(*documents: Document, config: RetrieverConfig | None = None) -> MagicMock:
    retriever = MagicMock(spec=BaseRetriever, config=config or BM25RetrieverConfig())
    retriever.retrieve = AsyncMock(return_value=list(documents))
    return retriever


class SherloqueWhereTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.retrievers = [make_retriever(), make_retriever()]
        self.sherloque = Sherloque(MagicMock(), self.retrievers, ReciprocalRankFusion(), [])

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


class SherloqueSearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_fuses_retrieval_results_before_reranking(self) -> None:
        first_retriever = make_retriever(
            Document(id="one", title="One", text="First document", score=0.9),
            Document(id="two", title="Two", text="Second document", score=0.8),
        )
        second_retriever = make_retriever(
            Document(id="two", title="Two", text="Second document", score=0.95),
            Document(id="three", title="Three", text="Third document", score=0.7),
            config=VectorRetrieverConfig(),
        )
        expected = [Document(id="two", title="Two", text="Second document", score=0.99)]
        reranker = MagicMock()
        reranker.rank = AsyncMock(return_value=expected)
        search = Sherloque(
            MagicMock(),
            [first_retriever, second_retriever],
            ReciprocalRankFusion(),
            [reranker],
        )

        results = await search.search(query="query", limit=1)

        first_retriever.retrieve.assert_awaited_once_with(query="query", where=None)
        second_retriever.retrieve.assert_awaited_once_with(query="query", where=None)
        reranker.rank.assert_awaited_once()
        reranker_call = reranker.rank.await_args.kwargs
        self.assertEqual(reranker_call["query"], "query")
        self.assertEqual(reranker_call["top_k"], 1)
        self.assertEqual(
            [candidate.id for candidate in reranker_call["candidates"]],
            ["two", "one", "three"],
        )
        self.assertEqual(reranker_call["candidates"][0].text, "Second document")
        self.assertEqual(results, expected)

    async def test_returns_fused_results_without_rerankers(self) -> None:
        retriever = make_retriever(
            Document(id="one", title="One", text="First document", score=0.9),
            Document(id="two", title="Two", text="Second document", score=0.8),
        )
        search = Sherloque(MagicMock(), [retriever], ReciprocalRankFusion(), [])

        results = await search.search(query="query", limit=1)

        self.assertEqual([result.id for result in results], ["one"])
        self.assertEqual(results[0].text, "First document")

    async def test_weights_apply_before_reranking(self) -> None:
        first = Document(id="one", text="First")
        second = Document(id="two", text="Second")
        bm25 = make_retriever(first, second, config=BM25RetrieverConfig(weight=2))
        tfidf = make_retriever(config=TFIDFRetrieverConfig(weight=0))
        vector = make_retriever(second, first, config=VectorRetrieverConfig(weight=3))
        reranker = MagicMock()
        reranker.rank = AsyncMock(return_value=[first])
        search = Sherloque(
            MagicMock(), [bm25, tfidf, vector], ReciprocalRankFusion(), [reranker]
        )

        results = await search.search(query="query", limit=1)

        tfidf.retrieve.assert_not_awaited()
        candidates = reranker.rank.await_args.kwargs["candidates"]
        self.assertEqual([doc.id for doc in candidates], ["two", "one"])
        self.assertAlmostEqual(candidates[0].score, 2 / 62 + 3 / 61)
        self.assertEqual(results, [first])

    async def test_custom_fuser_receives_only_enabled_rankings(self) -> None:
        doc = Document(id="doc", text="Title")
        index = MagicMock(retrieve_tfidf=AsyncMock(return_value=[doc]))
        tfidf = TFIDFRetriever(index, TFIDFRetrieverConfig(weight=2))
        disabled = make_retriever(config=VectorRetrieverConfig(weight=0))
        fuser = MagicMock()
        fuser.fuse.return_value = [doc]
        search = Sherloque(index, [disabled, tfidf], fuser, [])

        results = await search.search(query="query", limit=1)

        disabled.retrieve.assert_not_awaited()
        fuser.fuse.assert_called_once_with(
            [Ranking([doc], weight=2, source="TFIDFRetriever")]
        )
        self.assertEqual(results, [doc])

    def test_all_configs_accept_weight_as_the_first_argument(self) -> None:
        for config in (BM25RetrieverConfig, TFIDFRetrieverConfig, VectorRetrieverConfig):
            self.assertEqual(config(2), config(weight=2))

    def test_all_configs_reject_invalid_weights(self) -> None:
        for config in (BM25RetrieverConfig, TFIDFRetrieverConfig, VectorRetrieverConfig):
            self.assertEqual(config().weight, 1)
            for weight in (-1, float("inf"), float("nan")):
                with self.subTest(config=config, weight=weight), self.assertRaises(ValueError):
                    config(weight=weight)


class SherloqueFromSettingsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        patcher = patch("sherloque.PostgresIndex.open", new=AsyncMock())
        self.open = patcher.start()
        self.open.return_value = MagicMock(config=HYBRID)
        self.addAsyncCleanup(patcher.stop)

    async def test_wires_one_index_and_provider_through_every_piece(self) -> None:
        engine, provider = MagicMock(), MagicMock()

        with patch("sherloque.default_model_provider") as default_provider:
            s = await Sherloque.from_settings(
                schema="docs", engine=engine, model_provider=provider
            )
            default_provider.assert_not_called()

        bm25, vector = s.retrievers
        self.assertIsInstance(bm25, BM25Retriever)
        self.assertIsInstance(vector, VectorRetriever)
        self.assertIsInstance(s.fuser, ReciprocalRankFusion)
        self.assertIs(bm25.index, s.index)
        self.assertIs(vector.index, s.index)
        self.assertIs(vector.model_client, provider)
        (reranker,) = s.rerankers
        self.assertIs(reranker.model_client, provider)
        self.assertIs(s.index, self.open.return_value)
        self.open.assert_awaited_once_with(engine=engine, schema="docs")

    async def test_builds_the_provider_from_settings(self) -> None:
        settings = Settings(
            openrouter_api_key="key",
            openrouter_embed_model="embed-x",
            openrouter_rerank_model="rerank-y",
        )

        s = await Sherloque.from_settings(
            schema="docs", settings=settings, engine=MagicMock()
        )

        provider = s.retrievers[1].model_client
        self.addAsyncCleanup(provider.aclose)
        self.assertIs(s.rerankers[0].model_client, provider)
        self.assertEqual(provider.api_key, "key")
        self.assertEqual(provider.embed_model, HYBRID.embedding.model)
        self.assertEqual(provider.rerank_model, "rerank-y")

    async def test_reranking_on_lexical_index_uses_provider_settings(self) -> None:
        self.open.return_value.config = IndexConfig()
        settings = Settings(
            openrouter_api_key="key",
            openrouter_embed_model="embed-x",
            openrouter_rerank_model="rerank-y",
        )
        with patch("sherloque.defaults.OpenRouterModelProvider") as provider:
            await Sherloque.from_settings(
                schema="docs",
                engine=MagicMock(),
                settings=settings,
                rerankers=[CrossEncoderRerankerConfig()],
            )
            provider.assert_called_once_with(
                api_key="key", embed_model="embed-x", rerank_model="rerank-y"
            )

    async def test_builds_only_the_requested_retrievers_in_order(self) -> None:
        configs = [VectorRetrieverConfig(top_k=30), BM25RetrieverConfig(top_k=50)]
        s = await Sherloque.from_settings(
            schema="docs",
            engine=MagicMock(),
            model_provider=MagicMock(),
            retrievers=configs,
        )

        vector, bm25 = s.retrievers
        self.assertIsInstance(vector, VectorRetriever)
        self.assertIsInstance(bm25, BM25Retriever)
        self.assertEqual([retriever.config for retriever in s.retrievers], configs)

    async def test_explicit_selection_requires_an_enabled_retriever(self) -> None:
        for configs in ([], [BM25RetrieverConfig(weight=0)]):
            with self.subTest(configs=configs), self.assertRaisesRegex(ValueError, "positive weight"):
                await Sherloque.from_settings(schema="docs", retrievers=configs)
        self.open.assert_not_awaited()

    async def test_custom_config_can_build_a_retriever_without_a_provider(self) -> None:
        doc = Document(id="custom", text="Custom result")

        class CustomConfig(RetrieverConfig):
            def build(self, context: BuildContext) -> BaseRetriever:
                return MagicMock(
                    spec=BaseRetriever, config=self, index=context.index,
                    retrieve=AsyncMock(return_value=[doc]),
                )

        with patch("sherloque.default_model_provider") as provider:
            search = await Sherloque.from_settings(
                schema="docs", engine=MagicMock(), retrievers=[CustomConfig(weight=2)],
                rerankers=[],
            )
            results = await search.search(query="query", limit=1)
            provider.assert_not_called()

        (custom,) = search.retrievers
        self.assertIs(custom.index, search.index)
        self.assertEqual([result.id for result in results], [doc.id])
        self.assertAlmostEqual(results[0].score, 2 / 61)

    async def test_vector_only_and_reranker_share_one_provider(self) -> None:
        with patch("sherloque.default_model_provider") as provider:
            search = await Sherloque.from_settings(
                schema="docs", engine=MagicMock(), retrievers=[VectorRetrieverConfig()],
                rerankers=[CrossEncoderRerankerConfig()],
            )
            provider.assert_called_once()

        (vector,) = search.retrievers
        self.assertIsInstance(vector, VectorRetriever)
        self.assertIs(vector.model_client, provider.return_value)
        self.assertIs(search.rerankers[0].model_client, vector.model_client)

    async def test_tfidf_can_run_alone_on_a_lexical_index(self):
        self.open.return_value.config = IndexConfig()
        config = TFIDFRetrieverConfig(top_k=20)
        with patch("sherloque.default_model_provider") as provider:
            search = await Sherloque.from_settings(
                schema="docs", engine=MagicMock(), retrievers=[config],
            )
            provider.assert_not_called()

        (tfidf,) = search.retrievers
        self.assertIsInstance(tfidf, TFIDFRetriever)
        self.assertIs(tfidf.index, search.index)
        self.assertIs(tfidf.config, config)
        doc = Document(id="one", text="First", score=0.8)
        search.index.retrieve_bm25 = AsyncMock()
        search.index.retrieve_tfidf = AsyncMock(return_value=[doc])

        results = await search.retrieve(query="BANANA")

        self.assertEqual([result.id for result in results], [doc.id])
        self.assertAlmostEqual(results[0].score, 1 / 61)
        search.index.retrieve_tfidf.assert_awaited_once_with(
            tokens=["banana"], top_k=20, where=None
        )
        search.index.retrieve_bm25.assert_not_awaited()

    async def test_zero_vector_weight_skips_embedding_and_vector_search(self):
        with patch("sherloque.default_model_provider") as provider:
            search = await Sherloque.from_settings(
                schema="docs",
                engine=MagicMock(),
                retrievers=[BM25RetrieverConfig(weight=2), VectorRetrieverConfig(weight=0)],
                rerankers=[],
            )
            provider.assert_not_called()
        self.assertEqual(len(search.retrievers), 1)
        first = Document(id="one", text="First")
        second = Document(id="two", text="Second")
        search.index.retrieve_bm25 = AsyncMock(return_value=[first, second])
        search.index.retrieve_vector = AsyncMock()

        results = await search.search(query="query", limit=2)

        self.assertEqual([doc.id for doc in results], ["one", "two"])
        self.assertAlmostEqual(results[0].score, 2 / 61)
        self.assertEqual(await search.retrieve(query="query"), results)
        search.index.retrieve_vector.assert_not_awaited()

    async def test_raw_rankings_can_be_fused_twice_without_repeating_retrieval(self):
        fuser = MagicMock()
        provider = MagicMock(rerank=AsyncMock())
        search = await Sherloque.from_settings(
            schema="docs",
            engine=MagicMock(),
            model_provider=provider,
            retrievers=[BM25RetrieverConfig(weight=2), TFIDFRetrieverConfig()],
            fuser=fuser,
            rerankers=[CrossEncoderRerankerConfig()],
        )
        search.index.retrieve_bm25 = AsyncMock(return_value=[
            Document(id="a", text="First", score=5.0),
            Document(id="c", text="Shared", score=3.0),
        ])
        search.index.retrieve_tfidf = AsyncMock(return_value=[
            Document(id="b", text="Second", score=0.9),
            Document(id="c", text="Shared", score=0.5),
        ])

        where = {"lang": "en"}
        rankings = await search.retrieve_rankings(query="query", where=where)

        self.assertEqual(ReciprocalRankFusion().fuse(rankings)[0].id, "c")
        self.assertEqual(BordaCountFusion().fuse(rankings)[0].id, "a")
        bm25, tfidf = rankings
        self.assertEqual((bm25.source, bm25.weight), ("BM25Retriever", 2))
        self.assertEqual((tfidf.source, tfidf.weight), ("TFIDFRetriever", 1))
        self.assertEqual([(d.id, d.score) for d in bm25.documents], [("a", 5.0), ("c", 3.0)])
        self.assertEqual([(d.id, d.score) for d in tfidf.documents], [("b", 0.9), ("c", 0.5)])
        for retrieve in (search.index.retrieve_bm25, search.index.retrieve_tfidf):
            retrieve.assert_awaited_once()
            self.assertEqual(retrieve.await_args.kwargs["where"], parse_metadata_filter(where))
        fuser.fuse.assert_not_called()
        provider.rerank.assert_not_awaited()

    async def test_retrieve_fuses_with_configured_weights_before_reranking(self):
        provider = MagicMock()
        provider.embed = AsyncMock(return_value=[[0.1]])
        provider.rerank = AsyncMock()
        fuser = MagicMock()
        first = Document(id="first", text="First")
        second = Document(id="second", text="Second")
        fuser.fuse.return_value = [second, first]
        search = await Sherloque.from_settings(
            schema="docs", engine=MagicMock(), model_provider=provider,
            retrievers=[
                BM25RetrieverConfig(weight=3),
                TFIDFRetrieverConfig(weight=2),
                VectorRetrieverConfig(weight=1),
            ],
            fuser=fuser,
            rerankers=[CrossEncoderRerankerConfig()],
        )
        search.index.retrieve_bm25 = AsyncMock(return_value=[first])
        search.index.retrieve_tfidf = AsyncMock(return_value=[second, first])
        search.index.retrieve_vector = AsyncMock(return_value=[second])

        results = await search.retrieve(query="query")

        fuser.fuse.assert_called_once_with(
            [
                Ranking([first], 3, source="BM25Retriever"),
                Ranking([second, first], 2, source="TFIDFRetriever"),
                Ranking([second], 1, source="VectorRetriever"),
            ]
        )
        self.assertEqual(results, [second, first])
        provider.rerank.assert_not_awaited()

    async def test_reranks_all_fused_candidates_before_applying_result_limit(self):
        shared = Document(id="shared", text="Shared")
        lexical = Document(id="keyword", text="Keyword")
        semantic = Document(id="vector", text="Vector")
        provider = MagicMock()
        provider.embed = AsyncMock(return_value=[[0.1]])
        provider.rerank = AsyncMock(return_value=[(2, 0.95), (0, 0.5), (1, 0.1)])
        search = await Sherloque.from_settings(
            schema="docs", engine=MagicMock(), model_provider=provider,
            retrievers=[BM25RetrieverConfig(weight=1), VectorRetrieverConfig(weight=2)],
            rerankers=[CrossEncoderRerankerConfig()],
        )
        search.index.retrieve_bm25 = AsyncMock(return_value=[lexical, shared])
        search.index.retrieve_vector = AsyncMock(return_value=[semantic, shared])

        results = await search.search(query="query", limit=1)

        provider.rerank.assert_awaited_once_with(
            query="query", documents=["Shared", "Vector", "Keyword"]
        )
        self.assertEqual([doc.id for doc in results], [lexical.id])
        self.assertEqual(results[0].score, 0.95)

    async def test_lexical_defaults_need_no_provider(self):
        self.open.return_value.config = IndexConfig()
        with patch("sherloque.default_model_provider") as provider:
            search = await Sherloque.from_settings(schema="docs", engine=MagicMock())
            provider.assert_not_called()
        self.assertEqual(len(search.retrievers), 1)
        self.assertIsInstance(search.retrievers[0], BM25Retriever)
        self.assertIsInstance(search.fuser, ReciprocalRankFusion)
        self.assertEqual(search.rerankers, [])
        with patch("sherloque.default_model_provider") as provider:
            with self.assertRaisesRegex(ValueError, "embeddings enabled"):
                await Sherloque.from_settings(
                    schema="docs", engine=MagicMock(), retrievers=[VectorRetrieverConfig()]
                )
            provider.assert_not_called()

    async def test_explicit_rerankers_override_index_defaults(self):
        for config, rerankers in [(HYBRID, []), (IndexConfig(), [CrossEncoderRerankerConfig()])]:
            self.open.return_value.config = config
            search = await Sherloque.from_settings(
                schema="docs",
                engine=MagicMock(),
                model_provider=MagicMock(),
                rerankers=rerankers,
            )
            self.assertEqual(len(search.rerankers), len(rerankers))

    async def test_title_match_reranks_without_a_model_provider(self):
        with patch("sherloque.default_model_provider") as provider:
            search = await Sherloque.from_settings(
                schema="docs",
                engine=MagicMock(),
                retrievers=[BM25RetrieverConfig()],
                rerankers=[TitleMatchRerankerConfig()],
            )
            search.index.retrieve_bm25 = AsyncMock(return_value=[
                Document(id="a", text="Python in the body"),
                Document(id="b", title="Python basics", text="Second"),
            ])

            results = await search.search(query="python", limit=1)

        provider.assert_not_called()
        self.assertEqual([doc.id for doc in results], ["b"])

    async def test_rerankers_run_in_order_before_the_final_limit(self):
        provider = MagicMock()
        provider.rerank = AsyncMock(return_value=[(1, 0.9), (0, 0.1)])
        fuser = BordaCountFusion()
        search = await Sherloque.from_settings(
            "docs",
            [BM25RetrieverConfig()],
            fuser,
            [TitleMatchRerankerConfig(), CrossEncoderRerankerConfig()],
            engine=MagicMock(),
            model_provider=provider,
        )
        search.index.retrieve_bm25 = AsyncMock(return_value=[
            Document(id="a", text="First"),
            Document(id="b", title="Query examples", text="Second"),
        ])

        results = await search.search(query="query", limit=1)

        self.assertIs(search.fuser, fuser)
        provider.rerank.assert_awaited_once_with(query="query", documents=["Second", "First"])
        self.assertEqual([(doc.id, doc.score) for doc in results], [("a", 0.9)])
