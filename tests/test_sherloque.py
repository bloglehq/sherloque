import unittest
from unittest.mock import AsyncMock, MagicMock

from sherloque import Sherloque
from sherloque.metadata_filtering import (
    InvalidMetadataFilterError,
    parse_metadata_filter,
)
from sherloque.retrieve import BaseRetriever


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
