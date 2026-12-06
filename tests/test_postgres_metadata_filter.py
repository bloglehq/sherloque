import unittest

from sqlalchemy import Integer, column, select, values
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import create_async_engine

from sherloque.config import get_settings
from sherloque.index.postgres_metadata_filter import compile_metadata_filter
from sherloque.metadata_filtering import parse_metadata_filter

DOCUMENTS = {
    1: {"status": "published", "lang": "en", "pages": 120, "author": "Rowling"},
    2: {"status": "published", "lang": "de", "pages": 9},
    3: {"status": "draft", "lang": "en", "pages": "many"},
    4: {"status": "published", "lang": "en", "pages": 350.5, "draft": False},
    5: {},
    6: {"title": "Harry Potter", "pages": 100},
}


class PostgresMetadataFilterTests(unittest.IsolatedAsyncioTestCase):
    """Runs each filter over DOCUMENTS and checks which ids match."""

    async def asyncSetUp(self) -> None:
        try:
            database_url = get_settings().engine_async_str
        except ValueError:
            self.skipTest("test database is not configured")
        self.engine = create_async_engine(database_url)

    async def asyncTearDown(self) -> None:
        if hasattr(self, "engine"):
            await self.engine.dispose()

    async def matching_ids(self, where: dict) -> set[int]:
        docs = values(
            column("id", Integer), column("metadata", JSONB), name="docs"
        ).data(list(DOCUMENTS.items()))
        condition = compile_metadata_filter(
            parse_metadata_filter(where), docs.c.metadata
        )
        async with self.engine.connect() as connection:
            result = await connection.execute(select(docs.c.id).where(condition))
            return set(result.scalars())

    async def assert_matches(self, cases: dict[str, tuple[dict, set[int]]]) -> None:
        for name, (where, expected) in cases.items():
            with self.subTest(name, where=where):
                self.assertEqual(await self.matching_ids(where), expected)

    async def test_equality(self) -> None:
        await self.assert_matches({
            "string": ({"status": "published"}, {1, 2, 4}),
            "explicit $eq": ({"status": {"$eq": "draft"}}, {3}),
            "int equals float": ({"pages": 100.0}, {6}),
            "number is not a string": ({"pages": "100"}, set()),
            "bool": ({"draft": False}, {4}),
            "bool is not an int": ({"draft": 0}, set()),
            "missing key": ({"nope": "x"}, set()),
        })

    async def test_ordering_compares_numbers_not_text(self) -> None:
        # As text, "9" > "100". Document 3's "many" must not abort the query.
        await self.assert_matches({
            "$gt": ({"pages": {"$gt": 100}}, {1, 4}),
            "$gte": ({"pages": {"$gte": 100}}, {1, 4, 6}),
            "$lt": ({"pages": {"$lt": 100}}, {2}),
            "$lte with a float": ({"pages": {"$lte": 120.0}}, {1, 2, 6}),
        })

    async def test_composites(self) -> None:
        await self.assert_matches({
            "and": ({"$and": [{"status": "published"}, {"lang": "en"}]}, {1, 4}),
            "or": ({"$or": [{"lang": "de"}, {"status": "draft"}]}, {2, 3}),
            "or of a nested and": (
                {
                    "$or": [
                        {
                            "$and": [
                                {"status": "published"},
                                {"lang": "en"},
                                {"pages": {"$gt": 100}},
                            ]
                        },
                        {"author": "Rowling"},
                        {"title": "Harry Potter"},
                    ]
                },
                {1, 4, 6},
            ),
            # Without parentheses this would be read as (de AND published) OR en.
            "and of an or": (
                {
                    "$and": [
                        {"status": "published"},
                        {"$or": [{"lang": "de"}, {"pages": {"$gt": 300}}]},
                    ]
                },
                {2, 4},
            ),
        })

    async def test_quotes_are_data_not_sql(self) -> None:
        await self.assert_matches({
            "apostrophe in value": ({"author": "O'Brien"}, set()),
            "injection in value": ({"author": "x' OR '1'='1"}, set()),
            "injection in key": ({"1=1 OR status": "published"}, set()),
            "injection in ordering key": (
                {"x') OR true --": {"$gt": 1}},
                set(),
            ),
        })
