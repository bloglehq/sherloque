from contextlib import asynccontextmanager

import sqlalchemy as sa
import sqlalchemy.ext.asyncio as sa_async
from fastapi import FastAPI

from sherloque.config import get_settings
from sherloque_server.api import router
from sherloque_server.db.tables import Base


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = sa_async.create_async_engine(get_settings().engine_async_str)
    app.state.engine = engine
    app.state.session_factory = sa_async.async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with engine.begin() as conn:
            await conn.execute(
                sa.schema.CreateSchema(Base.metadata.schema, if_not_exists=True)
            )
            await conn.run_sync(Base.metadata.create_all)
        yield
    finally:
        await engine.dispose()


app = FastAPI(title="Sherloque", lifespan=lifespan)
app.include_router(router)
