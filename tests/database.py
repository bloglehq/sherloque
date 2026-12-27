import unittest
from uuid import uuid4

from pgvector.asyncpg import register_vector
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from sherloque.config import get_settings
from sherloque.embed import EmbeddingConfig
from sherloque.index import IndexConfig, PostgresIndex

EMBED_DIM = 768
HYBRID = IndexConfig(
    embedding=EmbeddingConfig(model="qwen/qwen3-embedding-4b", dim=EMBED_DIM, normalize=True)
)


class DatabaseTestCase(unittest.IsolatedAsyncioTestCase):
    config = HYBRID
    engine: AsyncEngine

    async def asyncSetUp(self) -> None:
        try:
            database_url = get_settings().engine_async_str
        except ValueError:
            self.skipTest("test database is not configured")

        self.schema = f"sherloque_test_{uuid4().hex}"
        self.engine = create_async_engine(
            database_url,
            connect_args={
                "server_settings": {"search_path": f"{self.schema},public"}
            },
        )
        self.index = await PostgresIndex.create(self.engine, self.schema, self.config)
        await self.engine.dispose()  # Register codecs only after installing pgvector.

        @event.listens_for(self.engine.sync_engine, "connect")
        def register_vector_type(dbapi_connection, _connection_record):
            dbapi_connection.run_async(register_vector)

    async def asyncTearDown(self) -> None:
        if not hasattr(self, "engine"):
            return
        try:
            async with self.engine.begin() as connection:
                await connection.execute(
                    text(f"DROP SCHEMA IF EXISTS {self.schema} CASCADE")
                )
        finally:
            await self.engine.dispose()
