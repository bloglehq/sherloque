from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, StringConstraints

from sherloque.index import IndexConfig


class CreateIndex(BaseModel, extra="forbid"):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    config: IndexConfig = IndexConfig()


class IndexSummary(BaseModel, from_attributes=True):
    id: UUID
    name: str


class Index(IndexSummary):
    config: IndexConfig


__all__ = [
    "CreateIndex",
    "Index",
    "IndexSummary",
]
