import logging
from abc import abstractmethod
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.ext.asyncio.engine import AsyncConnection

from sherloque.document import Document
from sherloque.index import PostgresIndex
from sherloque.utils import preprocess_text

LOG = logging.getLogger(__name__)


class CrawlerBase:
    def __init__(self, engine: AsyncEngine):
        self.engine = engine

    async def preprocess(self, text: str) -> list[str]:
        return preprocess_text(text)

    async def add_to_index(
        self,
        conn: AsyncConnection,
        url: str,
        text: str,
        title: Optional[str] = None,
    ) -> int:
        """Index a page. Use one writer per index."""
        LOG.info(f"Indexing URL: {url}")
        doc_id = await PostgresIndex.document_id_for_url(conn, url)
        if doc_id is not None:
            LOG.info(f"URL {url} already indexed. Skipping ...")
            return doc_id

        tokens = await self.preprocess(text)
        doc_id = await PostgresIndex.insert_document(
            conn, url, Document(text=text, title=title), tokens
        )
        await PostgresIndex.refresh(conn)
        LOG.info(f"Finished indexing URL: {url}")
        return doc_id

    async def add_link_ref(
        self, conn: AsyncConnection, url_from: str, url_to: str, link_text
    ):
        """Add a link between two pages"""
        pass

    @abstractmethod
    async def crawl(self, pages: list[str], *args, **kwargs):
        pass


__all__ = [
    "CrawlerBase",
]
