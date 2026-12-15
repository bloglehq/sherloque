import unittest

from sherloque.document import Document
from sherloque.fuse import BordaCountFusion, Ranking, ReciprocalRankFusion


class BordaCountFusionTests(unittest.TestCase):
    def test_weighted_points_can_favor_a_first_place_over_two_last_places(self):
        a, b, c, d, e = [Document(id=name, text=name) for name in "ABCDE"]
        rankings = [Ranking([a, b, c], weight=2), Ranking([d, e, c])]

        results = BordaCountFusion().fuse(rankings)

        self.assertEqual(
            [(doc.id, doc.score) for doc in results],
            [("A", 6), ("B", 4), ("C", 3), ("D", 3), ("E", 2)],
        )
        self.assertIsNone(a.score)
        self.assertEqual(ReciprocalRankFusion().fuse(rankings)[0].id, "C")

    def test_each_list_uses_its_own_length_and_merges_by_id(self):
        a = Document(id="a", text="First", score=0.9)
        b = Document(id="b", text="Second")
        other_b = Document(id="b", text="Second", metadata={"lang": "en"})
        rankings = [Ranking([a, b], weight=0.5), Ranking([other_b])]

        results = BordaCountFusion().fuse(rankings)

        self.assertEqual([(doc.id, doc.score) for doc in results], [("b", 1.5), ("a", 1)])
        self.assertEqual(results[0].metadata, {"lang": "en"})
        self.assertEqual(a.score, 0.9)

    def test_empty_and_disabled_rankings_contribute_nothing(self):
        disabled = Ranking([Document(id="a", text="First")], weight=0)
        self.assertEqual(BordaCountFusion().fuse([Ranking([]), disabled]), [])
