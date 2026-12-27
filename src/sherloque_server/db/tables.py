from uuid import UUID, uuid4

import sqlalchemy as sa
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    metadata = sa.MetaData(schema="platform")


class IndexTable(Base):
    __tablename__ = "indexes"
    __table_args__ = (sa.UniqueConstraint("tenant_id", "name"),)

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    tenant_id: Mapped[UUID]
    name: Mapped[str] = mapped_column(sa.Text)

    @property
    def schema_name(self) -> str:
        return f"idx_{self.id.hex}"
