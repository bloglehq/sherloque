import math
import unittest
from collections import Counter
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.schema import DropSchema

from sherloque.config import get_settings
from sherloque.crawler.base import CrawlerBase
from sherloque.document import Document
from sherloque.index import IndexConfig, PostgresIndex
from sherloque.query_engine import QueryEngine
from sherloque.retrieve import (
    BM25Retriever,
    BM25RetrieverConfig,
    TFIDFRetriever,
    TFIDFRetrieverConfig,
)
from tests.database import DatabaseTestCase


class TFIDFRetrieverUnitTests(unittest.IsolatedAsyncioTestCase):
    async def test_preprocesses_query_and_uses_config(self) -> None:
        index = MagicMock(spec=PostgresIndex)
        document = Document(id="banana", text="banana recipe", score=0.8)
        index.retrieve_tfidf = AsyncMock(return_value=[document])
        retriever = TFIDFRetriever(index, TFIDFRetrieverConfig(top_k=4))

        results = await retriever.retrieve(query="BANANA recipes, banana!")

        index.retrieve_tfidf.assert_awaited_once_with(
            tokens=["banana", "recipe", "banana"], top_k=4, where=None
        )
        self.assertEqual(results, [document])

    async def test_preserves_zero_limit_override(self) -> None:
        index = MagicMock(spec=PostgresIndex)
        index.retrieve_tfidf = AsyncMock(return_value=[])
        retriever = TFIDFRetriever(index, TFIDFRetrieverConfig(top_k=4))

        self.assertEqual(await retriever.retrieve(query="banana", top_k=0), [])

        index.retrieve_tfidf.assert_awaited_once_with(
            tokens=["banana"], top_k=0, where=None
        )


class TFIDFRetrieverTests(DatabaseTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        documents = [
            ("Apple heavy", "apple apple banana"),
            ("Banana heavy", "apple banana banana"),
            (None, "apple carrot carrot carrot"),
            ("Unrelated", "date"),
            ("Empty", ""),
        ]
        frequencies = [Counter(body.split()) for _, body in documents]
        doc_freq = Counter(term for terms in frequencies for term in terms)
        self.doc_ids = []
        async with self.engine.begin() as connection:
            token_ids = {}
            for term, frequency in doc_freq.items():
                token_ids[term] = (
                    await connection.execute(
                        self.index._token.insert()
                        .values(token=term, doc_freq=frequency,
                                idf=math.log((len(documents) + 1) / (frequency + 0.5)))
                        .returning(self.index._token.c._id)
                    )
                ).scalar_one()
            for (title, body), terms in zip(documents, frequencies, strict=True):
                norm = math.sqrt(sum(
                    (tf * math.log((len(documents) + 1) / (doc_freq[term] + 0.5))) ** 2
                    for term, tf in terms.items()
                ))
                doc_id = (
                    await connection.execute(
                        self.index._document.insert()
                        .values(
                            id=f"fixture/{len(self.doc_ids)}", title=title, full_text=body,
                            len=sum(terms.values()), tfidf_norm=norm,
                        )
                        .returning(self.index._document.c._id)
                    )
                ).scalar_one()
                self.doc_ids.append(doc_id)
                for term, frequency in terms.items():
                    await connection.execute(
                        self.index._term_doc_stats.insert().inline().values(
                            doc_id=doc_id, token_id=token_ids[term], tf=frequency
                        )
                    )
            zero_token_id = (
                await connection.execute(
                    self.index._token.insert().values(token="unused", doc_freq=0)
                    .returning(self.index._token.c._id)
                )
            ).scalar_one()
            await connection.execute(
                self.index._term_doc_stats.insert().inline().values(
                    doc_id=self.doc_ids[-1], token_id=zero_token_id, tf=0
                )
            )
        self.retriever = TFIDFRetriever(self.index, TFIDFRetrieverConfig())

    async def test_cosine_scores_use_full_document_norms_and_bm25_idf(self) -> None:
        results = await self.retriever.retrieve(query="banana")

        apple_idf = math.log(6 / 3.5)
        banana_idf = math.log(6 / 2.5)
        self.assertEqual([doc.title for doc in results], ["Banana heavy", "Apple heavy"])
        self.assertAlmostEqual(
            results[0].score,
            2 * banana_idf / math.hypot(apple_idf, 2 * banana_idf),
        )
        self.assertAlmostEqual(
            results[1].score,
            banana_idf / math.hypot(2 * apple_idf, banana_idf),
        )
        self.assertEqual(results[0].text, "apple banana banana")
        self.assertEqual(results[0].id, "fixture/1")

    async def test_query_frequency_changes_ranking_and_identical_vectors_score_one(self) -> None:
        apple_results = await self.retriever.retrieve(query="apple apple banana")
        banana_results = await self.retriever.retrieve(query="apple banana banana")

        self.assertEqual(apple_results[0].title, "Apple heavy")
        self.assertEqual(banana_results[0].title, "Banana heavy")
        self.assertAlmostEqual(apple_results[0].score, 1.0)
        self.assertAlmostEqual(banana_results[0].score, 1.0)
        self.assertIsNone(apple_results[-1].title)
        self.assertTrue(all(0 < doc.score <= 1 + 1e-12 for doc in apple_results))

    async def test_limits_empty_queries_and_unknown_vocabulary(self) -> None:
        for query in ("", "?!", "astronomy", "unused"):
            with self.subTest(query=query):
                self.assertEqual(await self.retriever.retrieve(query=query), [])
        self.assertEqual(await self.retriever.retrieve(query="apple", top_k=0), [])
        with self.assertRaisesRegex(DBAPIError, "LIMIT must not be negative"):
            await self.retriever.retrieve(query="apple", top_k=-1)
        results = await self.retriever.retrieve(query="apple", top_k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].title, "Apple heavy")
        self.assertEqual(
            await self.retriever.retrieve(query="banana astronomy"),
            await self.retriever.retrieve(query="banana"),
        )

    async def test_empty_corpus_returns_no_results(self) -> None:
        async with self.engine.begin() as connection:
            await connection.execute(self.index._term_doc_stats.delete())
            await connection.execute(self.index._token.delete())
            await connection.execute(self.index._document.delete())

        self.assertEqual(await self.retriever.retrieve(query="banana"), [])

    async def test_terms_in_every_document_have_positive_weight(self) -> None:
        common_idf = math.log(1 + 0.5 / (len(self.doc_ids) + 0.5))
        expected_scores = {}
        async with self.engine.begin() as connection:
            token_id = (
                await connection.execute(
                    self.index._token.insert()
                    .values(token="common", doc_freq=len(self.doc_ids), idf=common_idf)
                    .returning(self.index._token.c._id)
                )
            ).scalar_one()
            columns = self.index._document.c
            documents = (await connection.execute(select(
                columns._id, columns.id, columns.full_text, columns.len, columns.tfidf_norm
            ))).all()
            for document in documents:
                body = document.full_text + " common"
                norm = math.hypot(document.tfidf_norm, common_idf)
                expected_scores[document.id] = common_idf / norm
                await connection.execute(
                    self.index._document.update().where(
                        self.index._document.c._id == document._id
                    ).values(full_text=body, len=document.len + 1, tfidf_norm=norm)
                )
            await connection.execute(
                self.index._term_doc_stats.insert().inline(),
                [
                    {"doc_id": doc_id, "token_id": token_id, "tf": 1}
                    for doc_id in self.doc_ids
                ],
            )

        results = await self.retriever.retrieve(query="common")
        self.assertEqual({doc.id for doc in results}, expected_scores.keys())
        self.assertEqual(results[0].title, "Empty")
        self.assertAlmostEqual(results[0].score, 1)
        for document in results:
            self.assertGreater(document.score, 0)
            self.assertAlmostEqual(document.score, expected_scores[document.id])

    async def test_fuses_with_bm25_without_duplicate_documents(self) -> None:
        bm25 = BM25Retriever(self.index, BM25RetrieverConfig())
        engine = QueryEngine([bm25, self.retriever], [])

        results = await engine.search(query="banana")
        tfidf_results = await self.retriever.retrieve(query="banana")

        self.assertEqual(len(results), 2)
        self.assertEqual({doc.id for doc in results}, {doc.id for doc in tfidf_results})
        self.assertEqual(results[0].title, "Banana heavy")
        self.assertAlmostEqual(results[0].score, 2 / 61)


class TFIDFIngestionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        try:
            database_url = get_settings().engine_async_str
        except ValueError:
            self.skipTest("test database is not configured")
        self.schema = f"sherloque_tfidf_ingestion_{uuid4().hex}"
        self.engine = create_async_engine(
            database_url,
            connect_args={"server_settings": {"search_path": f"{self.schema},public"}},
        )
        self.index = await PostgresIndex.create(self.engine, self.schema, IndexConfig())
        self.crawler = CrawlerBase(self.engine)

    async def asyncTearDown(self) -> None:
        if not hasattr(self, "engine"):
            return
        try:
            async with self.engine.begin() as connection:
                await connection.execute(DropSchema(self.schema, cascade=True))
        finally:
            await self.engine.dispose()

    async def assert_idfs_and_norms(self, documents: dict[str, str]) -> dict[str, float]:
        frequencies = {url: Counter(body.split()) for url, body in documents.items()}
        doc_freq = Counter(term for counts in frequencies.values() for term in counts)
        async with self.engine.connect() as connection:
            norms = dict((await connection.execute(
                text("SELECT url, tfidf_norm FROM document")
            )).all())
            idfs = dict((await connection.execute(text("SELECT token, idf FROM token"))).all())
        self.assertEqual(idfs.keys(), doc_freq.keys())
        for term, frequency in doc_freq.items():
            self.assertAlmostEqual(idfs[term], math.log((len(documents) + 1) / (frequency + 0.5)))
        self.assertEqual(norms.keys(), documents.keys())
        for url, counts in frequencies.items():
            expected = math.sqrt(sum(
                (tf * math.log((len(documents) + 1) / (doc_freq[term] + 0.5))) ** 2
                for term, tf in counts.items()
            ))
            self.assertAlmostEqual(norms[url], expected)
        return norms

    async def test_ingestion_refreshes_old_norms_and_changes_ranking(self) -> None:
        documents = {
            "fixture://1": "apple apple apple banana banana",
            "fixture://2": "apple carrot",
            "fixture://3": "banana carrot carrot",
        }
        async with self.engine.begin() as connection:
            for url, body in documents.items():
                await self.crawler.add_to_index(connection, url, body, title=url)
        before = await self.assert_idfs_and_norms(documents)
        self.assertEqual((await self.index.retrieve_tfidf(["apple"], 1))[0].title, "fixture://1")
        for result in await self.index.retrieve_bm25(["apple"], 0, 0, 10):
            self.assertAlmostEqual(result.score, math.log(4 / 2.5))

        documents["fixture://4"] = "carrot"
        async with self.engine.begin() as connection:
            await self.crawler.add_to_index(connection, "fixture://4", "carrot")

        after = await self.assert_idfs_and_norms(documents)
        self.assertTrue(all(after[url] != norm for url, norm in before.items()))
        results = await self.index.retrieve_tfidf(["apple"], 10)
        self.assertEqual([doc.title for doc in results], ["fixture://2", "fixture://1"])
        self.assertAlmostEqual(results[0].score, math.log(2) / after["fixture://2"])
        for result in await self.index.retrieve_bm25(["apple"], 0, 0, 10):
            self.assertAlmostEqual(result.score, math.log(2))

    async def test_ingestion_preserves_positions_counts_and_document_ids(self) -> None:
        d = self.index._document
        t = self.index._token
        positions = self.index._token_position
        stats = self.index._term_doc_stats
        async with self.engine.begin() as connection:
            first_id = await self.crawler.add_to_index(
                connection, "fixture://1", "apple banana apple", title="First"
            )
            second_id = await self.crawler.add_to_index(connection, "fixture://2", "apple")
            ids = dict((await connection.execute(select(d.c._id, d.c.id))).all())
            self.assertEqual(set(ids), {first_id, second_id})
            self.assertNotEqual(ids[first_id], ids[second_id])
            occurrences = await connection.execute(
                select(positions.c.position, t.c.token)
                .select_from(positions.join(t))
                .where(positions.c.doc_id == first_id)
                .order_by(positions.c.position)
            )
            self.assertEqual(occurrences.all(), [(0, "apple"), (1, "banana"), (2, "apple")])
            frequencies = await connection.execute(
                select(stats.c.doc_id, t.c.token, stats.c.tf, t.c.doc_freq)
                .select_from(stats.join(t))
            )
            self.assertCountEqual(
                frequencies.all(),
                [
                    (first_id, "apple", 2, 2),
                    (first_id, "banana", 1, 1),
                    (second_id, "apple", 1, 2),
                ],
            )

        results = await self.index.retrieve_tfidf(["banana"], 10)
        self.assertEqual([(doc.id, doc.title) for doc in results], [(ids[first_id], "First")])

    async def test_empty_documents_and_duplicate_urls(self) -> None:
        async with self.engine.begin() as connection:
            first_id = await self.crawler.add_to_index(connection, "fixture://1", "apple")
        await self.assert_idfs_and_norms({"fixture://1": "apple"})
        results = await self.index.retrieve_tfidf(["apple"], 10)
        self.assertEqual(len(results), 1)
        self.assertAlmostEqual(results[0].score, 1)

        async with self.engine.begin() as connection:
            await self.crawler.add_to_index(connection, "fixture://empty", "")
        before = await self.assert_idfs_and_norms({"fixture://1": "apple", "fixture://empty": ""})
        self.assertEqual(before["fixture://empty"], 0)
        self.assertAlmostEqual((await self.index.retrieve_tfidf(["apple"], 10))[0].score, 1)

        self.crawler.preprocess = AsyncMock()
        async with self.engine.begin() as connection:
            duplicate_id = await self.crawler.add_to_index(connection, "fixture://1", "banana")
        self.crawler.preprocess.assert_not_awaited()
        self.assertEqual(duplicate_id, first_id)
        self.assertEqual((await self.index.retrieve_tfidf(["apple"], 10))[0].id, results[0].id)
        self.assertEqual(before, await self.assert_idfs_and_norms({"fixture://1": "apple", "fixture://empty": ""}))

    async def test_failed_ingestion_rolls_back_norms_and_term_statistics(self) -> None:
        async with self.engine.begin() as connection:
            await self.crawler.add_to_index(connection, "fixture://1", "apple")
        before = await self.assert_idfs_and_norms({"fixture://1": "apple"})
        with self.assertRaisesRegex(RuntimeError, "rollback"):
            async with self.engine.begin() as connection:
                await self.crawler.add_to_index(connection, "fixture://2", "banana")
                norm = (await connection.execute(
                    text("SELECT tfidf_norm FROM document WHERE url = 'fixture://1'")
                )).scalar_one()
                self.assertGreater(norm, before["fixture://1"])
                raise RuntimeError("rollback")
        self.assertEqual(before, await self.assert_idfs_and_norms({"fixture://1": "apple"}))
        async with self.engine.connect() as connection:
            self.assertEqual((await connection.execute(
                text("SELECT token, doc_freq FROM token")
            )).all(), [("apple", 1)])
            for table in ("token_position", "term_doc_stats"):
                self.assertEqual((await connection.execute(
                    text(f"SELECT COUNT(*) FROM {table}")
                )).scalar_one(), 1)
