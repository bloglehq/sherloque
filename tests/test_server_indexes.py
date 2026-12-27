from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch
from uuid import UUID, uuid4

import sqlalchemy as sa
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from sherloque.config import get_settings
from sherloque.index import PostgresIndex
from sherloque_server.db.tables import IndexTable
from sherloque_server.main import app

URL = "/api/v1/indexes"


class ServerIndexTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        try:
            _ = get_settings().engine_async_str
        except ValueError:
            self.skipTest("test database is not configured")

        await self.enterAsyncContext(app.router.lifespan_context(app))
        self.client = await self.enterAsyncContext(
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
        )
        self.name = f"test-{uuid4().hex}"

    async def has_schema(self, schema):
        async with app.state.engine.connect() as conn:
            return await conn.run_sync(lambda c: sa.inspect(c).has_schema(schema))

    async def test_index_routes(self):
        config = {"embedding": {"model": "test", "dim": 16, "normalize": True}}
        body = {"name": self.name, "config": config}
        response = await self.client.post(URL, json=body)
        self.assertEqual(response.status_code, 201)
        index = response.json()
        path = f"{URL}/{index['id']}"
        schema = f"idx_{UUID(index['id']).hex}"
        try:
            self.assertTrue(await self.has_schema(schema))
            self.assertEqual(index, {"id": index["id"], **body})
            self.assertEqual((await self.client.get(path)).json(), index)
            summary = {"id": index["id"], "name": self.name}
            self.assertIn(summary, (await self.client.get(URL)).json())
            duplicate = await self.client.post(URL, json=body)
            self.assertEqual(duplicate.status_code, 409)
        finally:
            deleted = await self.client.delete(path)

        self.assertEqual(deleted.status_code, 204)
        self.assertFalse(await self.has_schema(schema))
        self.assertEqual((await self.client.get(path)).status_code, 404)
        self.assertEqual((await self.client.delete(path)).status_code, 404)
        self.assertNotIn(summary, (await self.client.get(URL)).json())

    async def test_name_and_config(self):
        for body in ({}, {"name": " "}, {"name": self.name, "config": {"embedding": {}}}):
            response = await self.client.post(URL, json=body)
            self.assertEqual(response.status_code, 422)

        response = await self.client.post(URL, json={"name": self.name})
        self.assertEqual(response.status_code, 201)
        index = response.json()
        try:
            self.assertEqual(index["config"], {"embedding": None})
        finally:
            await self.client.delete(f"{URL}/{index['id']}")

    async def test_failed_creation_rolls_back_schema_and_registry(self):
        create = PostgresIndex.create_in_transaction

        async def fail_after_create(conn, schema, config):
            await create(conn, schema, config)
            raise RuntimeError(schema)

        with (
            patch.object(PostgresIndex, "create_in_transaction", fail_after_create),
            self.assertRaises(RuntimeError) as error,
        ):
            await self.client.post(URL, json={"name": self.name})

        self.assertFalse(await self.has_schema(str(error.exception)))
        async with app.state.engine.connect() as conn:
            stmt = sa.select(IndexTable.id).where(IndexTable.name == self.name)
            self.assertIsNone(await conn.scalar(stmt))

    async def test_commit_failure_reaches_client_before_success_response(self):
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            with patch.object(AsyncSession, "commit", side_effect=RuntimeError) as commit:
                response = await client.get(URL, params={"commit": "true"})
                self.assertEqual(response.status_code, 200)
                commit.assert_not_awaited()

                response = await client.post(URL, json={"name": self.name})
                self.assertEqual(response.status_code, 500)
                commit.assert_awaited_once()

            # The failed create must leave the name available for a retry.
            response = await client.post(URL, json={"name": self.name})
            self.assertEqual(response.status_code, 201)
            path = f"{URL}/{response.json()['id']}"
            try:
                with patch.object(AsyncSession, "commit", side_effect=RuntimeError):
                    response = await client.delete(path)
                    self.assertEqual(response.status_code, 500)
                self.assertEqual((await client.get(path)).status_code, 200)
            finally:
                await client.delete(path)
