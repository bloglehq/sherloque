import hashlib
import json

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Column,
    Connection,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Select,
    Table,
    Text,
    UniqueConstraint,
    bindparam,
    cast,
    func,
    select,
    text,
    true,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.ext.asyncio import AsyncConnection
from sqlalchemy.ext.asyncio.engine import AsyncEngine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.schema import CreateSchema

from sherloque.document import Document
from sherloque.metadata_filtering import MetadataFilterTreeNode

from .postgres_metadata_filter import compile_metadata_filter


class _SchemaVector(Vector):
    """pgvector's usual value conversion with a schema-qualified SQL type."""

    cache_ok = True

    def __init__(self, dim: int, schema: str):
        super().__init__(dim)
        self.schema = schema


@compiles(_SchemaVector, "postgresql")
def _compile_schema_vector(vector_type, compiler, **_kwargs):
    schema = compiler.dialect.identifier_preparer.quote_identifier(vector_type.schema)
    return f"{schema}.vector({vector_type.dim})"


class PostgresIndex:
    """A Postgres search index using an application-owned async engine.

    Initialization creates missing objects; it does not migrate existing tables.
    The caller remains responsible for disposing the engine.
    """

    EMBEDDING_DIMENSIONS = 768

    def __init__(self, engine: AsyncEngine, schema: str):
        if not schema or "\x00" in schema or len(schema.encode("utf-8")) > 63:
            raise ValueError("schema must contain 1–63 UTF-8 bytes and no null bytes")
        self.engine = engine
        self.schema = schema
        self._metadata = MetaData(schema=schema)

        self._document = Table(
            "document",
            self._metadata,
            Column("_id", BigInteger, primary_key=True),
            Column("full_text", Text, nullable=False),
            Column("url", Text),
            Column("title", Text),
            Column("len", Integer, nullable=False),
            Column("embedding", Vector(self.EMBEDDING_DIMENSIONS)),
            Column("metadata", JSONB),
            CheckConstraint("len >= 0"),
            CheckConstraint("url IS NOT NULL OR title IS NOT NULL"),
        )
        self._token = Table(
            "token",
            self._metadata,
            Column("_id", BigInteger, primary_key=True),
            Column("token", Text, nullable=False, unique=True),
            Column("doc_freq", BigInteger, nullable=False, server_default="0"),
            CheckConstraint("doc_freq >= 0"),
        )
        self._token_position = Table(
            "token_position",
            self._metadata,
            Column("_id", BigInteger, primary_key=True),
            Column(
                "doc_id",
                BigInteger,
                ForeignKey(self._document.c._id, ondelete="CASCADE"),
                nullable=False,
            ),
            Column(
                "token_id",
                BigInteger,
                ForeignKey(self._token.c._id, ondelete="CASCADE"),
                nullable=False,
            ),
            Column("position", Integer, nullable=False),
            CheckConstraint("position >= 0"),
            UniqueConstraint("doc_id", "token_id", "position"),
        )
        self._term_doc_stats = Table(
            "term_doc_stats",
            self._metadata,
            Column("_id", BigInteger, primary_key=True),
            Column(
                "token_id",
                BigInteger,
                ForeignKey(self._token.c._id, ondelete="CASCADE"),
                nullable=False,
            ),
            Column(
                "doc_id",
                BigInteger,
                ForeignKey(self._document.c._id, ondelete="CASCADE"),
                nullable=False,
            ),
            Column("tf", BigInteger, nullable=False),
            CheckConstraint("tf >= 0"),
            UniqueConstraint("token_id", "doc_id"),
        )
        self._link = Table(
            "link",
            self._metadata,
            Column("_id", BigInteger, primary_key=True),
            Column(
                "from_doc_id",
                BigInteger,
                ForeignKey(self._document.c._id, ondelete="CASCADE"),
                nullable=False,
            ),
            Column(
                "to_doc_id",
                BigInteger,
                ForeignKey(self._document.c._id, ondelete="CASCADE"),
                nullable=False,
            ),
            UniqueConstraint("from_doc_id", "to_doc_id"),
        )

        for table, columns in (
            (self._document, ("url", "title")),
            (self._token, ("token",)),
            (self._token_position, ("token_id", "doc_id")),
            (self._term_doc_stats, ("token_id", "doc_id")),
            (self._link, ("to_doc_id", "from_doc_id")),
        ):
            for column in columns:
                Index(f"{table.name}_{column}_idx", table.c[column])

        Index(
            "document_metadata_gin_idx",
            self._document.c.metadata,
            postgresql_using="gin",
            postgresql_ops={"metadata": "jsonb_path_ops"},
        )

        self._embedding_index = Index(
            "document_embedding_hnsw",
            self._document.c.embedding,
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        )

    async def initialize(self) -> None:
        """Create the schema, pgvector extension, tables, and indexes atomically.

        The database role needs permission to create the schema and, if pgvector
        is not already installed, the extension. Existing pgvector installations
        are reused in their original schema.
        """
        async with self.engine.begin() as connection:
            await connection.execute(CreateSchema(self.schema, if_not_exists=True))
            await connection.execute(
                text("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
            )
            vector_schema = await self._get_vector_schema(connection)
            self._document.c.embedding.type = _SchemaVector(
                self.EMBEDDING_DIMENSIONS, vector_schema
            )
            quote = connection.dialect.identifier_preparer.quote_identifier
            self._embedding_index.dialect_options["postgresql"]["ops"] = {
                "embedding": f"{quote(vector_schema)}.vector_cosine_ops",
            }
            await connection.run_sync(self._create_tables_and_indexes)

    async def _get_vector_schema(self, connection: AsyncConnection) -> str:
        return (
            await connection.execute(
                text("""
                    SELECT n.nspname
                    FROM pg_catalog.pg_extension e
                    JOIN pg_catalog.pg_namespace n ON n.oid = e.extnamespace
                    WHERE e.extname = 'vector'
                """)
            )
        ).scalar_one()

    def _create_tables_and_indexes(self, connection: Connection) -> None:
        self._metadata.create_all(connection)
        # create_all skips indexes on tables that already exist.
        for table in self._metadata.tables.values():
            for index in table.indexes:
                index.create(connection, checkfirst=True)

    @staticmethod
    def _doc_hash(db_id, doc_full_text: str):
        payload = json.dumps(
            [db_id, doc_full_text],
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _bm25_statement(
        self,
        tokens: list[str],
        k1: float,
        b: float,
        top_k: int,
        where: MetadataFilterTreeNode | None,
    ) -> Select:
        d, t, tds = self._document, self._token, self._term_doc_stats
        k1_ = bindparam("k1", k1, type_=Float)
        b_ = bindparam("b", b, type_=Float)

        q_tokens = (
            select(t.c._id.label("token_id"), t.c.doc_freq)
            .where(t.c.token.in_(tokens))
            .cte("q_tokens")
        )
        # Corpus statistics stay unfiltered: a metadata filter narrows which
        # documents are returned, not how rare a term is.
        stats = select(
            cast(func.count(), Float).label("total_docs"),
            cast(func.avg(d.c.len), Float).label("avgdl"),
        ).cte("stats")

        idf = func.ln(
            (stats.c.total_docs - q_tokens.c.doc_freq + 0.5)
            / (q_tokens.c.doc_freq + 0.5)
            + 1
        )
        tf = (tds.c.tf * (k1_ + 1)) / (
            tds.c.tf + k1_ * (1 - b_ + b_ * d.c.len / stats.c.avgdl)
        )
        score = cast(func.sum(idf * tf), Float).label("score")

        statement = (
            select(
                d.c.title.label("doc_title"),
                d.c.full_text.label("doc_full_text"),
                d.c._id.label("doc_id"),
                d.c.metadata.label("doc_metadata"),
                score,
            )
            .select_from(
                tds.join(q_tokens, tds.c.token_id == q_tokens.c.token_id)
                .join(d, tds.c.doc_id == d.c._id)
                .join(stats, true())  # CROSS JOIN
            )
            .group_by(d.c._id)
            .order_by(score.desc())
            .limit(top_k)
        )
        if where is not None:
            statement = statement.where(compile_metadata_filter(where, d.c.metadata))
        return statement

    async def retrieve_bm25(
        self,
        tokens: list[str],
        k1: float,
        b: float,
        top_k: int,
        where: MetadataFilterTreeNode | None = None,
    ) -> list[Document]:
        async with self.engine.connect() as conn:
            cur = await conn.execute(self._bm25_statement(tokens, k1, b, top_k, where))
            rows = [
                Document(
                    id=self._doc_hash(row.doc_id, row.doc_full_text),
                    title=row.doc_title,
                    text=row.doc_full_text,
                    metadata=row.doc_metadata,
                    score=row.score,
                )
                for row in cur
            ]
        return rows

    async def retrieve_vector(
        self,
        query_embedding: list[float],
        top_k: int,
        where: MetadataFilterTreeNode | None = None,
    ) -> list[Document]:
        """Return indexed documents with cosine distance, lowest first."""
        # Bind a standard Postgres array, then cast on the server. This works
        # whether or not the borrowed engine has custom pgvector codecs.
        async with self.engine.connect() as conn:
            vector_schema = await self._get_vector_schema(conn)
            query_vector = cast(
                bindparam("query_embedding", type_=ARRAY(Float)),
                _SchemaVector(self.EMBEDDING_DIMENSIONS, vector_schema),
            )
            quote = conn.dialect.identifier_preparer.quote_identifier
            distance = self._document.c.embedding.op(
                f"OPERATOR({quote(vector_schema)}.<=>)", return_type=Float
            )(query_vector)

            if where is not None:
                await conn.execute(
                    text("SET LOCAL hnsw.iterative_scan = relaxed_order")
                )

            nearest = (
                select(
                    self._document.c._id.label("doc_id"),
                    self._document.c.title.label("doc_title"),
                    self._document.c.full_text.label("doc_full_text"),
                    self._document.c.metadata.label("doc_metadata"),
                    distance.label("distance"),
                )
                .where(self._document.c.embedding.is_not(None))
                .order_by(distance)
                .limit(top_k)
            )
            if where is not None:
                nearest = nearest.where(
                    compile_metadata_filter(where, self._document.c.metadata)
                )
            # relaxed_order can return rows slightly out of distance order,
            # and rank fusion scores by position. Re-sort the top_k rows
            # outside the index scan. MATERIALIZED stops Postgres from
            # inlining the CTE, which would merge the two ORDER BYs back
            # into one.
            candidates = nearest.cte("candidates").prefix_with("MATERIALIZED")
            stmt = select(candidates).order_by(candidates.c.distance)
            rows = await conn.execute(stmt, {"query_embedding": query_embedding})
            return [
                Document(
                    id=self._doc_hash(row.doc_id, row.doc_full_text),
                    title=row.doc_title,
                    text=row.doc_full_text,
                    metadata=row.doc_metadata,
                    score=1 - row.distance,
                )
                for row in rows
            ]


__all__ = [
    "PostgresIndex",
]
