import asyncio
import os

from sqlalchemy.ext.asyncio import create_async_engine

from sherloque import IndexConfig, PostgresIndex, Sherloque
from sherloque.document import Document


async def main():
    engine = create_async_engine(os.environ["DB_DIRECT_ASYNC_STR"])
    try:
        await PostgresIndex.create(engine, "help_center", IndexConfig())
        search = await Sherloque.from_settings(schema="help_center", engine=engine)

        await search.upsert(Document(
            id="reset",
            title="Reset your password",
            text="Use the password reset link on the sign-in page.",
            metadata={"section": "accounts", "version": 2},
        ))
        await search.upsert(Document(
            id="invoice",
            title="Download an invoice",
            text="Open billing and select an invoice to download.",
            metadata={"section": "billing", "version": 1},
        ))

        results = await search.search(query="password", limit=5)
        for doc in results:
            print(doc.id, doc.title)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
