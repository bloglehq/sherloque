import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from sherloque import IndexConfig, Sherloque
from sherloque.config import Settings
from sherloque.document import Document
from sherloque.embed import BaseEmbedder, Embedder
from sherloque.fuse import BordaCountFusion, ReciprocalRankFusion
from sherloque.metadata_filtering import (
    InvalidMetadataFilterError,
    parse_metadata_filter,
)
from sherloque.rank import CrossEncoderReRanker, TitleMatchReranker
from sherloque.retrieve import (
    BaseRetriever,
    BM25Retriever,
    BM25RetrieverConfig,
    RetrievalResult,
    RetrieverConfig,
    TFIDFRetriever,
    VectorRetriever,
)
from tests.database import HYBRID


def make_retriever(*documents: Document, config: RetrieverConfig | None = None) -> MagicMock:
    retriever = MagicMock(spec=BaseRetriever, config=config or RetrieverConfig())
    retriever.retrieve = AsyncMock(return_value=list(documents))
    return retriever


class SherloqueWhereTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.retrievers = [make_retriever(), make_retriever()]
        self.sherloque = Sherloque(
            index=MagicMock(),
            retrievers=self.retrievers,
            fuser=ReciprocalRankFusion(),
            rerankers=[],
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


class SherloqueSearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_fuses_retrieval_results_before_reranking(self) -> None:
        first_retriever = make_retriever(
            Document(id="one", title="One", text="First document", score=0.9),
            Document(id="two", title="Two", text="Second document", score=0.8),
        )
        second_retriever = make_retriever(
            Document(id="two", title="Two", text="Second document", score=0.95),
            Document(id="three", title="Three", text="Third document", score=0.7),
        )
        expected = [Document(id="two", title="Two", text="Second document", score=0.99)]
        reranker = MagicMock()
        reranker.rank = AsyncMock(return_value=expected)
        search = Sherloque(
            index=MagicMock(),
            retrievers=[first_retriever, second_retriever],
            fuser=ReciprocalRankFusion(),
            rerankers=[reranker],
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
        search = Sherloque(
            index=MagicMock(),
            retrievers=[retriever],
            fuser=ReciprocalRankFusion(),
            rerankers=[],
        )

        results = await search.search(query="query", limit=1)

        self.assertEqual([result.id for result in results], ["one"])
        self.assertEqual(results[0].text, "First document")

    async def test_weights_apply_before_reranking(self) -> None:
        first = Document(id="one", text="First")
        second = Document(id="two", text="Second")
        bm25 = make_retriever(first, second, config=BM25RetrieverConfig(weight=2))
        tfidf = make_retriever(config=RetrieverConfig(weight=0))
        vector = make_retriever(second, first, config=RetrieverConfig(weight=3))
        reranker = MagicMock()
        reranker.rank = AsyncMock(return_value=[first])
        search = Sherloque(
            index=MagicMock(),
            retrievers=[bm25, tfidf, vector],
            fuser=ReciprocalRankFusion(),
            rerankers=[reranker],
        )

        results = await search.search(query="query", limit=1)

        tfidf.retrieve.assert_not_awaited()
        candidates = reranker.rank.await_args.kwargs["candidates"]
        self.assertEqual([doc.id for doc in candidates], ["two", "one"])
        self.assertAlmostEqual(candidates[0].score, 2 / 62 + 3 / 61)
        self.assertEqual(results, [first])

    async def test_custom_fuser_only_receives_results_from_enabled_retrievers(self) -> None:
        doc = Document(id="doc", text="Title")
        index = MagicMock(retrieve_tfidf=AsyncMock(return_value=[doc]))
        tfidf = TFIDFRetriever(index, RetrieverConfig(weight=2))
        disabled = make_retriever(config=RetrieverConfig(weight=0))
        fuser = MagicMock()
        fuser.fuse.return_value = [doc]
        search = Sherloque(
            index=index,
            retrievers=[disabled, tfidf],
            fuser=fuser,
            rerankers=[],
        )

        results = await search.search(query="query", limit=1)

        disabled.retrieve.assert_not_awaited()
        fuser.fuse.assert_called_once_with([RetrievalResult([doc], weight=2)])
        self.assertEqual(results, [doc])

    def test_configs_share_weight_and_candidate_count(self) -> None:
        for config in (RetrieverConfig, BM25RetrieverConfig):
            self.assertEqual(config().weight, 1)
            self.assertEqual(config().top_k, 10)
            custom = config(weight=2, top_k=20)
            self.assertEqual((custom.weight, custom.top_k), (2, 20))

    def test_retriever_configs_require_keyword_arguments(self) -> None:
        for config in (RetrieverConfig, BM25RetrieverConfig):
            with self.subTest(config=config), self.assertRaises(TypeError):
                config(2, 20)

    def test_all_configs_reject_invalid_weights(self) -> None:
        for config in (RetrieverConfig, BM25RetrieverConfig):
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
        self.assertEqual(bm25.config, BM25RetrieverConfig())
        self.assertEqual(vector.config, RetrieverConfig())
        self.assertIsInstance(s.fuser, ReciprocalRankFusion)
        self.assertIs(bm25.index, s.index)
        self.assertIs(vector.index, s.index)
        self.assertIsInstance(vector.embedder, Embedder)
        self.assertIs(vector.embedder.config, s.index.config.embedding)
        self.assertIs(vector.embedder.provider, provider)
        (reranker,) = s.rerankers
        self.assertIsInstance(reranker, CrossEncoderReRanker)
        self.assertIs(reranker.engine, engine)
        self.assertIs(reranker.model_client, provider)
        self.assertIs(s.index, self.open.return_value)
        self.open.assert_awaited_once_with(engine=engine, schema="docs")

    async def test_search_prefix_override_only_reaches_vector_retrieval(self) -> None:
        provider = AsyncMock()
        provider.embed.return_value = [[0.1]]
        provider.rerank.return_value = [(0, 1.0)]
        search = await Sherloque.from_settings(
            schema="docs", engine=MagicMock(), model_provider=provider
        )
        bm25, vector = search.retrievers
        bm25.retrieve = AsyncMock(return_value=[Document(id="a", text="Recipe")])
        search.index.retrieve_vector = AsyncMock(return_value=[])

        await search.search(query="bread", limit=1, query_prefix="recipe: ")

        bm25.retrieve.assert_awaited_once_with(query="bread", where=None)
        self.assertEqual(provider.embed.await_args.kwargs["documents"], ["recipe: bread"])
        provider.rerank.assert_awaited_once_with(query="bread", documents=["Recipe"])
        self.assertIs(vector.embedder.config, search.index.config.embedding)

    async def test_builds_the_provider_from_settings(self) -> None:
        settings = Settings(
            openrouter_api_key="key",
            openrouter_embed_model="embed-x",
            openrouter_rerank_model="rerank-y",
        )

        s = await Sherloque.from_settings(
            schema="docs", settings=settings, engine=MagicMock()
        )

        provider = s.retrievers[1].embedder.provider
        self.addAsyncCleanup(provider.aclose)
        self.assertIs(s.rerankers[0].model_client, provider)
        self.assertEqual(provider.api_key, "key")
        self.assertEqual(provider.embed_model, HYBRID.embedding.model)
        self.assertEqual(provider.rerank_model, "rerank-y")

    async def test_lexical_defaults_need_no_provider(self):
        self.open.return_value.config = IndexConfig()
        with patch("sherloque.default_model_provider") as provider:
            search = await Sherloque.from_settings(schema="docs", engine=MagicMock())
            provider.assert_not_called()
        self.assertEqual(len(search.retrievers), 1)
        self.assertIsInstance(search.retrievers[0], BM25Retriever)
        self.assertIsInstance(search.fuser, ReciprocalRankFusion)
        self.assertEqual(search.rerankers, [])


class SherloqueCompositionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.index = MagicMock(config=HYBRID)

    def test_index_must_be_passed_by_keyword(self) -> None:
        with self.assertRaises(TypeError):
            Sherloque(
                self.index,
                retrievers=[make_retriever()],
                fuser=ReciprocalRankFusion(),
                rerankers=[],
            )

    async def test_tfidf_can_run_alone_on_a_lexical_index(self):
        self.index.config = IndexConfig()
        tfidf = TFIDFRetriever(self.index, RetrieverConfig(top_k=20))
        search = Sherloque(
            index=self.index,
            retrievers=[tfidf],
            fuser=ReciprocalRankFusion(),
            rerankers=[],
        )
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
        embedder = MagicMock(spec=BaseEmbedder, config=HYBRID.require_embedding())
        search = Sherloque(
            index=self.index,
            retrievers=[
                BM25Retriever(self.index, BM25RetrieverConfig(weight=2)),
                VectorRetriever(self.index, RetrieverConfig(weight=0), embedder),
            ],
            fuser=ReciprocalRankFusion(),
            rerankers=[],
        )
        first = Document(id="one", text="First")
        second = Document(id="two", text="Second")
        search.index.retrieve_bm25 = AsyncMock(return_value=[first, second])
        search.index.retrieve_vector = AsyncMock()

        results = await search.search(query="query", limit=2)

        self.assertEqual([doc.id for doc in results], ["one", "two"])
        self.assertAlmostEqual(results[0].score, 2 / 61)
        self.assertEqual(await search.retrieve(query="query"), results)
        embedder.embed_query.assert_not_awaited()
        search.index.retrieve_vector.assert_not_awaited()

    async def test_raw_results_can_be_fused_twice_without_repeating_retrieval(self):
        fuser = MagicMock()
        provider = MagicMock(rerank=AsyncMock())
        search = Sherloque(
            index=self.index,
            retrievers=[
                BM25Retriever(self.index, BM25RetrieverConfig(weight=2)),
                TFIDFRetriever(self.index, RetrieverConfig()),
            ],
            fuser=fuser,
            rerankers=[CrossEncoderReRanker(self.index.engine, provider)],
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
        results = await search.retrieve_raw(query="query", where=where)

        self.assertEqual(ReciprocalRankFusion().fuse(results)[0].id, "c")
        self.assertEqual(BordaCountFusion().fuse(results)[0].id, "a")
        bm25, tfidf = results
        self.assertEqual(bm25.weight, 2)
        self.assertEqual(tfidf.weight, 1)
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
        embedder = Embedder(
            config=self.index.config.require_embedding(), provider=provider
        )
        fuser = MagicMock()
        first = Document(id="first", text="First")
        second = Document(id="second", text="Second")
        fuser.fuse.return_value = [second, first]
        search = Sherloque(
            index=self.index,
            retrievers=[
                BM25Retriever(self.index, BM25RetrieverConfig(weight=3)),
                TFIDFRetriever(self.index, RetrieverConfig(weight=2)),
                VectorRetriever(self.index, RetrieverConfig(weight=1), embedder),
            ],
            fuser=fuser,
            rerankers=[CrossEncoderReRanker(self.index.engine, provider)],
        )
        search.index.retrieve_bm25 = AsyncMock(return_value=[first])
        search.index.retrieve_tfidf = AsyncMock(return_value=[second, first])
        search.index.retrieve_vector = AsyncMock(return_value=[second])

        results = await search.retrieve(query="query")

        fuser.fuse.assert_called_once_with(
            [
                RetrievalResult([first], 3),
                RetrievalResult([second, first], 2),
                RetrievalResult([second], 1),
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
        embedder = Embedder(
            config=self.index.config.require_embedding(), provider=provider
        )
        search = Sherloque(
            index=self.index,
            retrievers=[
                BM25Retriever(self.index, BM25RetrieverConfig()),
                VectorRetriever(self.index, RetrieverConfig(weight=2), embedder),
            ],
            fuser=ReciprocalRankFusion(),
            rerankers=[CrossEncoderReRanker(self.index.engine, provider)],
        )
        search.index.retrieve_bm25 = AsyncMock(return_value=[lexical, shared])
        search.index.retrieve_vector = AsyncMock(return_value=[semantic, shared])

        results = await search.search(query="query", limit=1)

        provider.rerank.assert_awaited_once_with(
            query="query", documents=["Shared", "Vector", "Keyword"]
        )
        self.assertEqual([doc.id for doc in results], [lexical.id])
        self.assertEqual(results[0].score, 0.95)

    async def test_title_match_reranks_without_a_model_provider(self):
        search = Sherloque(
            index=self.index,
            retrievers=[BM25Retriever(self.index, BM25RetrieverConfig())],
            fuser=ReciprocalRankFusion(),
            rerankers=[TitleMatchReranker()],
        )
        search.index.retrieve_bm25 = AsyncMock(return_value=[
            Document(id="a", text="Python in the body"),
            Document(id="b", title="Python basics", text="Second"),
        ])

        results = await search.search(query="python", limit=1)

        self.assertEqual([doc.id for doc in results], ["b"])

    async def test_rerankers_run_in_order_before_the_final_limit(self):
        provider = MagicMock()
        provider.rerank = AsyncMock(return_value=[(1, 0.9), (0, 0.1)])
        fuser = BordaCountFusion()
        search = Sherloque(
            index=self.index,
            retrievers=[BM25Retriever(self.index, BM25RetrieverConfig())],
            fuser=fuser,
            rerankers=[
                TitleMatchReranker(),
                CrossEncoderReRanker(self.index.engine, provider),
            ],
        )
        search.index.retrieve_bm25 = AsyncMock(return_value=[
            Document(id="a", text="First"),
            Document(id="b", title="Query examples", text="Second"),
        ])

        results = await search.search(query="query", limit=1)

        self.assertIs(search.fuser, fuser)
        provider.rerank.assert_awaited_once_with(query="query", documents=["Second", "First"])
        self.assertEqual([(doc.id, doc.score) for doc in results], [("a", 0.9)])
