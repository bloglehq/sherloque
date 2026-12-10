import unittest

from sherloque.metadata_filtering import (
    CompositeMetadataFilterNode,
    CompositeOperatorEnum,
    InvalidMetadataFilterError,
    InvalidMetadataFilterSyntaxError,
    MetadataFilterTreeNode,
    PrimitiveMetadataFilterNode,
    PrimitiveOperatorEnum,
    parse_metadata_filter,
)


def pnode(
    key: str,
    value: str | float | bool,
    op: PrimitiveOperatorEnum = PrimitiveOperatorEnum.EQ,
) -> MetadataFilterTreeNode:
    return PrimitiveMetadataFilterNode(key=key, value=value, operator=op)


def cnode(
    op: CompositeOperatorEnum, children: tuple[MetadataFilterTreeNode, ...]
) -> MetadataFilterTreeNode:
    return CompositeMetadataFilterNode(operator=op, children=children)


class FilterTreeTests(unittest.TestCase):
    def test_parser_simple_eq(self):
        filter_inp = {"status": "published"}
        actual = pnode("status", "published")
        out = parse_metadata_filter(filter_inp)
        self.assertEqual(out, actual)

    def test_parser_explicit_eq(self):
        filter_inp = {"status": {"$eq": "published"}}
        actual = pnode("status", "published", PrimitiveOperatorEnum.EQ)
        out = parse_metadata_filter(filter_inp)
        self.assertEqual(out, actual)

    def test_parser_simple_and(self):
        filter_inp = {
            "$and": [
                {"status": "published"},
                {"lang": "en"},
            ]
        }

        p0 = pnode("status", "published", PrimitiveOperatorEnum.EQ)
        p1 = pnode("lang", "en", PrimitiveOperatorEnum.EQ)
        actual = cnode(CompositeOperatorEnum.AND, (p0, p1))
        out = parse_metadata_filter(filter_inp)

        self.assertEqual(out, actual)

    def test_parser_or_composed_and_and_simple_eq(self):
        filter_inp = {
            "$or": [
                {"$and": [{"status": "published"}, {"lang": "en"}]},
                {"author": "Rowling"},
            ]
        }

        p0 = pnode("status", "published", PrimitiveOperatorEnum.EQ)
        p1 = pnode("lang", "en", PrimitiveOperatorEnum.EQ)
        c0 = cnode(CompositeOperatorEnum.AND, (p0, p1))
        p2 = pnode("author", "Rowling", PrimitiveOperatorEnum.EQ)

        actual = cnode(CompositeOperatorEnum.OR, (c0, p2))
        out = parse_metadata_filter(filter_inp)

        self.assertEqual(out, actual)

    def test_parser_fails_for_single_child_in_and(self):
        filter_inp = {
            "$and": [{"status": "published"},]
        }
        with self.assertRaises(InvalidMetadataFilterSyntaxError):
            parse_metadata_filter(filter_inp)

    def test_parser_fails_for_empty_and(self):
        filter_inp = {
            "$and": [],
        }
        with self.assertRaises(InvalidMetadataFilterSyntaxError):
            parse_metadata_filter(filter_inp)


# Any of our own filter errors is acceptable here. What these tests guard
# against is a crash with an unrelated exception (AttributeError,
# StopIteration, ...) or, worse, a filter that is silently accepted.
FILTER_ERRORS = InvalidMetadataFilterError


class FilterParserRejectsBadInputTests(unittest.TestCase):
    def assert_rejected(self, cases: dict[str, object]) -> None:
        for name, filter_inp in cases.items():
            with self.subTest(name, filter=filter_inp):  # noqa: SIM117
                with self.assertRaises(FILTER_ERRORS):
                    parse_metadata_filter(filter_inp)  # type: ignore[arg-type]

    def test_rejects_non_dict_filter(self):
        self.assert_rejected({
            "string": "status",
            "list": [{"status": "published"}],
            "none": None,
            "int": 1,
        })

    def test_rejects_wrong_number_of_keys(self):
        self.assert_rejected({
            "empty dict": {},
            "two fields": {"status": "published", "lang": "en"},
            "composite next to field": {
                "$and": [{"status": "published"}, {"lang": "en"}],
                "author": "Rowling",
            },
        })

    def test_rejects_malformed_composites(self):
        for op in ("$and", "$or"):
            self.assert_rejected({
                f"{op} with a dict": {op: {"status": "published"}},
                f"{op} with a string": {op: "status"},
                f"{op} with one child": {op: [{"status": "published"}]},
                f"{op} empty": {op: []},
                f"{op} with non-dict children": {op: ["status", "lang"]},
                f"{op} with an invalid nested child": {
                    op: [{"status": "published"}, {}],
                },
            })

    def test_rejects_unknown_dollar_keys_at_top_level(self):
        # A key starting with "$" is an operator, not a field name.
        self.assert_rejected({
            "unsupported logical op": {"$not": [{"status": "draft"}]},
            "primitive op used as a field": {"$gt": 5},
            "eq used as a field": {"$eq": "published"},
        })

    def test_rejects_malformed_operator_dicts(self):
        self.assert_rejected({
            "empty operator dict": {"page": {}},
            "two operators": {"page": {"$gt": 1, "$lt": 5}},
            "unknown operator": {"title": {"$like": "harry%"}},
            "operator without dollar": {"page": {"gt": 5}},
        })

    def test_rejects_unsupported_value_types(self):
        self.assert_rejected({
            "none shorthand": {"status": None},
            "none explicit": {"status": {"$eq": None}},
            "list shorthand": {"lang": ["en", "de"]},
            "list explicit": {"lang": {"$eq": ["en", "de"]}},
            "nested dict operand": {"status": {"$eq": {"a": 1}}},
        })

    def test_rejects_ordering_on_non_numbers(self):
        # DECISION: ordering only makes sense for numbers (Chroma agrees).
        # Change these if you decide otherwise.
        self.assert_rejected({
            "string gt": {"title": {"$gt": "abc"}},
            "string lte": {"title": {"$lte": "abc"}},
            "bool gt": {"draft": {"$gt": True}},
        })

    def test_rejects_non_string_key(self):
        self.assert_rejected({"int key": {1: "published"}})

    def test_rejects_ordering_on_nan(self):
        self.assert_rejected({
            "nan gt": {"length": {"$gt": float('nan')}},
            "nan lte": {"length": {"$lte": float('nan')}},
        })


class FilterParserAcceptsNumbersTests(unittest.TestCase):
    """Guards against the rejection rules above being too strict."""

    def test_ordering_ops_accept_ints_and_floats(self):
        cases = {
            "$gt": PrimitiveOperatorEnum.GT,
            "$gte": PrimitiveOperatorEnum.GTE,
            "$lt": PrimitiveOperatorEnum.LT,
            "$lte": PrimitiveOperatorEnum.LTE,
        }
        for op_str, op in cases.items():
            for value in (10, 4.5):
                with self.subTest(op=op_str, value=value):
                    out = parse_metadata_filter({"page": {op_str: value}})
                    self.assertEqual(out, pnode("page", value, op))

    def test_eq_accepts_bool(self):
        self.assertEqual(
            parse_metadata_filter({"draft": False}), pnode("draft", False)
        )
