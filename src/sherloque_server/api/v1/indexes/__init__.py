from typing import Annotated
from uuid import UUID

import sqlalchemy as sa
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.dialects import postgresql as pg
from sqlalchemy.ext.asyncio import AsyncSession

from sherloque.index import PostgresIndex
from sherloque.index.postgres import _config_table
from sherloque_server.db.tables import IndexTable
from sherloque_server.models.index_models import CreateIndex, Index, IndexSummary
from sherloque_server.utils import get_session_dependency

router = APIRouter(prefix="/indexes", tags=["indexes"])

# All requests share one tenant until authentication supplies the tenant ID.
DEFAULT_TENANT_ID = UUID(int=0)


@router.get("")
async def list_indexes(
    session: Annotated[
        AsyncSession,
        Depends(get_session_dependency(), scope="function"),
    ],
) -> list[IndexSummary]:
    stmt = (
        sa.select(IndexTable)
        .where(IndexTable.tenant_id == DEFAULT_TENANT_ID)
        .order_by(IndexTable.name)
    )
    rows = await session.scalars(stmt)
    return [IndexSummary.model_validate(row) for row in rows]


@router.post("", status_code=201)
async def create_index(
    body: CreateIndex,
    session: Annotated[
        AsyncSession,
        Depends(get_session_dependency(commit=True), scope="function"),
    ],
) -> Index:
    stmt = (
        pg.insert(IndexTable)
        .values(tenant_id=DEFAULT_TENANT_ID, name=body.name)
        .on_conflict_do_nothing(index_elements=[IndexTable.tenant_id, IndexTable.name])
        .returning(IndexTable)
    )
    index = await session.scalar(stmt)
    if index is None:
        raise HTTPException(status_code=409, detail="Index name already exists")

    await PostgresIndex.create_in_transaction(
        await session.connection(), index.schema_name, body.config
    )
    return Index(id=index.id, name=index.name, config=body.config)


@router.get("/{index_id}")
async def get_index(
    index_id: UUID,
    session: Annotated[
        AsyncSession,
        Depends(get_session_dependency(), scope="function"),
    ],
) -> Index:
    # Keep a concurrent delete from dropping the schema while we read its config.
    stmt = (
        sa.select(IndexTable)
        .where(IndexTable.tenant_id == DEFAULT_TENANT_ID, IndexTable.id == index_id)
        .with_for_update(read=True)
    )
    index = await session.scalar(stmt)
    if index is None:
        raise HTTPException(status_code=404, detail="Index not found")

    table = _config_table(sa.MetaData(schema=index.schema_name))
    config = await session.scalar(sa.select(table.c.config))
    return Index(id=index.id, name=index.name, config=config)


@router.delete("/{index_id}", status_code=204)
async def delete_index(
    index_id: UUID,
    session: Annotated[
        AsyncSession,
        Depends(get_session_dependency(commit=True), scope="function"),
    ],
) -> None:
    stmt = (
        sa.delete(IndexTable)
        .where(IndexTable.tenant_id == DEFAULT_TENANT_ID, IndexTable.id == index_id)
        .returning(IndexTable)
    )
    index = await session.scalar(stmt)
    if index is None:
        raise HTTPException(status_code=404, detail="Index not found")

    await session.execute(sa.schema.DropSchema(index.schema_name, cascade=True))
