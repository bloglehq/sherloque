import unittest

from sherloque.document import Document
from sherloque.fuse import ReciprocalRankFusion
from sherloque.retrieve import RetrievalResult


class ReciprocalRankFusionTests(unittest.TestCase):
    def test_combines_rankings_for_duplicate_documents(self) -> None:
        first = [
            Document(id="one", title="One", text="First document", score=0.9),
            Document(id="two", title="Two", text="Second document", score=0.8),
        ]
        second = [
            Document(
                id="two", title="Two", text="Second document",
                metadata={"lang": "en"}, score=0.95,
            ),
            Document(id="three", title="Three", text="Third document", score=0.7),
        ]

        results = ReciprocalRankFusion().fuse(
            [RetrievalResult(first), RetrievalResult(second)]
        )

        self.assertEqual([result.id for result in results], ["two", "one", "three"])
        self.assertAlmostEqual(results[0].score, 1 / 62 + 1 / 61)
        self.assertEqual(results[0].title, "Two")
        self.assertEqual(results[0].text, "Second document")
        self.assertEqual(results[0].metadata, {"lang": "en"})
        self.assertIsNot(results[0], first[1])
        self.assertEqual(first[1].score, 0.8)
        self.assertEqual(second[0].score, 0.95)

    def test_unscored_and_zero_scored_documents_are_fused_by_position(self) -> None:
        documents = [
            Document(id="one", text="Unscored document"),
            Document(id="two", text="Zero scored document", score=0.0),
        ]

        results = ReciprocalRankFusion().fuse([RetrievalResult(documents)])

        self.assertEqual([result.id for result in results], ["one", "two"])
        self.assertAlmostEqual(results[0].score, 1 / 61)
        self.assertAlmostEqual(results[1].score, 1 / 62)
        self.assertIsNone(documents[0].score)
        self.assertEqual(documents[1].score, 0.0)

    def test_empty_rankings_return_no_results(self) -> None:
        fusion = ReciprocalRankFusion()
        self.assertEqual(fusion.fuse([]), [])
        self.assertEqual(fusion.fuse([RetrievalResult([]), RetrievalResult([])]), [])

    def test_weights_change_order_and_scale_each_rank_contribution(self) -> None:
        one = Document(id="one", text="First", score=100)
        two = Document(id="two", text="Second", score=0.1)
        raw = [
            RetrievalResult([one, two], weight=1),
            RetrievalResult([two, one], weight=3),
        ]

        results = ReciprocalRankFusion(k=10).fuse(raw)

        self.assertEqual([doc.id for doc in results], ["two", "one"])
        self.assertAlmostEqual(results[0].score, 1 / 12 + 3 / 11)
        self.assertAlmostEqual(results[1].score, 1 / 11 + 3 / 12)
        self.assertEqual(one.score, 100)
        self.assertEqual(two.score, 0.1)

    def test_zero_weight_excludes_documents_and_metadata(self) -> None:
        enabled = RetrievalResult([Document(id="one", text="First")])
        disabled = RetrievalResult(
            [Document(id="one", text="Other"), Document(id="two", text="Second")],
            weight=0,
        )
        fusion = ReciprocalRankFusion()
        self.assertEqual(fusion.fuse([enabled, disabled]), fusion.fuse([enabled]))
        self.assertEqual(fusion.fuse([disabled]), [])

    def test_rejects_invalid_weights_and_negative_k(self) -> None:
        for weight in (-1, float("nan"), float("inf")):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                RetrievalResult([], weight=weight)
        with self.assertRaises(ValueError):
            ReciprocalRankFusion(k=-1)
