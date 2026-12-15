import unittest

from sherloque.document import Document
from sherloque.rank import TitleMatchReranker


class TitleMatchRerankerTests(unittest.IsolatedAsyncioTestCase):
    async def test_promotes_whole_phrases_and_preserves_scores_and_order(self):
        candidates = [
            Document(id="a", text="Python async", score=0.9),
            Document(id="b", title="Python asyncio", text="B", score=0.8),
            Document(id="c", title="Guide to PYTHON  async", text="C", score=0.7),
            Document(id="d", title="Async Python", text="D", score=0.6),
            Document(id="e", title="Python async basics", text="E", score=0.5),
        ]

        results = await TitleMatchReranker().rank(
            query=" python async ", candidates=candidates, top_k=4
        )

        self.assertEqual(
            [(doc.id, doc.score) for doc in results],
            [("c", 0.7), ("e", 0.5), ("a", 0.9), ("b", 0.8)],
        )
        self.assertEqual([doc.id for doc in candidates], ["a", "b", "c", "d", "e"])

    async def test_treats_query_punctuation_literally(self):
        c = Document(title="C basics", text="C")
        cpp = Document(title="C++ basics", text="C++")
        results = await TitleMatchReranker().rank(
            query="C++", candidates=[c, cpp], top_k=1
        )
        self.assertEqual(results, [cpp])

    async def test_empty_input_and_blank_queries(self):
        reranker = TitleMatchReranker()
        docs = [Document(text="First"), Document(title="Title", text="Second")]
        self.assertEqual(await reranker.rank(query="title", candidates=[], top_k=1), [])
        self.assertEqual(await reranker.rank(query="  ", candidates=docs, top_k=1), docs[:1])
