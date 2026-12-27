from collections.abc import Awaitable, Callable

from pgvector.sqlalchemy import Vector
from pydantic import BaseModel, Field
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Select,
    Table,
    Text,
    UniqueConstraint,
    any_,
    bindparam,
    case,
    cast,
    func,
    inspect,
    literal,
    select,
    text,
    true,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio.engine import AsyncConnection, AsyncEngine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.schema import CreateSchema

from sherloque.document import Document
from sherloque.metadata_filtering import MetadataFilterTreeNode
from sherloque.utils import preprocess_text

from .postgres_metadata_filter import compile_metadata_filter


class EmbeddingConfig(BaseModel, frozen=True, extra="forbid", strict=True):
    model: str = Field(pattern=r"\S")
    # pgvector HNSW supports up to 2,000 dimensions for vector.
    dim: int = Field(gt=0, le=2000)
    normalize: bool


class IndexConfig(BaseModel, frozen=True, extra="forbid", strict=True):
    embedding: EmbeddingConfig | None = None

    @property
    def embeddings_enabled(self) -> bool:
        return self.embedding is not None

    def require_embedding(self) -> EmbeddingConfig:
        if self.embedding is None:
            raise ValueError(
                "Vector retrieval requires an index with embeddings enabled"
            )
        return self.embedding


def _validate_schema(schema: str) -> None:
    if not schema or "\x00" in schema or len(schema.encode("utf-8")) > 63:
        raise ValueError("schema must contain 1–63 UTF-8 bytes and no null bytes")


def _config_table(metadata: MetaData) -> Table:
    return Table(
        "index_config",
        metadata,
        Column("singleton", Boolean, primary_key=True, server_default=true()),
        Column("config", JSONB, nullable=False),
        CheckConstraint("singleton"),
    )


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

    Use create() for a new schema or open() for an existing index.
    The caller remains responsible for disposing the engine.
    """

    def __init__(
        self,
        engine: AsyncEngine,
        schema: str,
        config: IndexConfig,
        *,
        vector_schema: str,
    ):
        self.engine = engine
        self.schema = schema
        self._config = config
        self._metadata = MetaData(schema=schema)
        self._index_config = _config_table(self._metadata)
        self._vector_schema = vector_schema
        dim = config.embedding.dim if config.embedding else 768
        self._document = Table(
            "document",
            self._metadata,
            Column("_id", BigInteger, primary_key=True),
            Column("id", Text, nullable=False, unique=True),
            Column("full_text", Text, nullable=False),
            Column("url", Text),
            Column("title", Text),
            Column("len", Integer, nullable=False),
            Column("embedding", _SchemaVector(dim, vector_schema)),
            Column("metadata", JSONB),
            CheckConstraint("len >= 0"),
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

        if config.embeddings_enabled:
            quote = engine.dialect.identifier_preparer.quote_identifier
            Index(
                "document_embedding_hnsw",
                self._document.c.embedding,
                postgresql_using="hnsw",
                postgresql_ops={
                    "embedding": f"{quote(vector_schema)}.vector_cosine_ops"
                },
            )

    @property
    def config(self) -> IndexConfig:
        return self._config

    @classmethod
    async def create(
        cls, engine: AsyncEngine, schema: str, config: IndexConfig
    ) -> "PostgresIndex":
        """Atomically create a new index. Any existing schema is an error."""
        _validate_schema(schema)
        async with engine.begin() as connection:
            return await cls.create_in_transaction(connection, schema, config)

    @classmethod
    async def create_in_transaction(
        cls, connection: AsyncConnection, schema: str, config: IndexConfig
    ) -> "PostgresIndex":
        """Create an index as part of the caller's transaction."""
        _validate_schema(schema)
        await connection.execute(CreateSchema(schema))
        await connection.execute(
            text("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
        )
        vector_schema = (
            await connection.execute(
                text("""
            SELECT n.nspname
            FROM pg_catalog.pg_extension e
            JOIN pg_catalog.pg_namespace n ON n.oid = e.extnamespace
            WHERE e.extname = 'vector'
        """)
            )
        ).scalar_one()
        index = cls(connection.engine, schema, config, vector_schema=vector_schema)
        await connection.run_sync(index._metadata.create_all, checkfirst=False)
        await connection.execute(
            index._index_config.insert().values(config=config.model_dump(mode="json"))
        )
        return index

    @classmethod
    async def open(cls, engine: AsyncEngine, schema: str) -> "PostgresIndex":
        """Load an existing index without creating, migrating or repairing it."""
        _validate_schema(schema)
        table = _config_table(MetaData(schema=schema))
        async with engine.connect() as connection:
            tables = await connection.run_sync(
                lambda conn: inspect(conn).get_table_names(schema=schema)
            )
            if table.name not in tables:
                raise ValueError(f"No Sherloque index in schema {schema!r}")
            rows = (await connection.execute(select(table.c.config).limit(2))).all()
            if len(rows) != 1:
                raise ValueError("Expected exactly one index configuration")
            config = IndexConfig.model_validate(rows[0].config)
            # Read the actual vector type namespace and dimensions, independent
            # of the connection's search_path.
            column = (
                await connection.execute(
                    text("""
                SELECT v.nspname, a.atttypmod
                FROM pg_catalog.pg_attribute a
                JOIN pg_catalog.pg_class c ON c.oid = a.attrelid
                JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
                JOIN pg_catalog.pg_type t ON t.oid = a.atttypid
                JOIN pg_catalog.pg_namespace v ON v.oid = t.typnamespace
                JOIN pg_catalog.pg_extension e ON e.extnamespace = v.oid
                WHERE n.nspname = :schema AND c.relname = 'document'
                  AND a.attname = 'embedding' AND NOT a.attisdropped
                  AND t.typname = 'vector' AND e.extname = 'vector'
            """),
                    {"schema": schema},
                )
            ).one_or_none()
            if column is None:
                raise ValueError(f"Missing vector column in schema {schema!r}")
            index = cls(engine, schema, config, vector_schema=column.nspname)
            if column.atttypmod != index._document.c.embedding.type.dim:
                raise ValueError(
                    "Embedding dimensions do not match index configuration"
                )
            if any(t.name not in tables for t in index._metadata.tables.values()):
                raise ValueError(f"Incomplete Sherloque index in schema {schema!r}")
            return index

    async def upsert(self, document: Document) -> None:
        """Insert or fully replace one lexical document by its public ID."""
        if self.config.embeddings_enabled:
            raise ValueError("Upsert currently requires a lexical-only index")
        tokens = preprocess_text(document.text)
        d = self._document
        values = {
            "full_text": document.text,
            "len": len(tokens),
            "title": document.title,
            "metadata": document.metadata,
        }
        insert = pg_insert(d).values(id=document.id, **values)
        statement = insert.on_conflict_do_update(
            index_elements=[d.c.id], set_={key: insert.excluded[key] for key in values}
        ).returning(d.c._id)

        async def write(conn: AsyncConnection) -> None:
            # The upsert locks this document before we read its old terms.
            doc_id = (await conn.execute(statement)).scalar_one()
            token_ids = await self._resolve_tokens(conn, tokens)
            ordered = [token_ids[token] for token in tokens]
            removed = await self._update_doc_freq(conn, doc_id, set(token_ids.values()))
            await self._replace_terms(conn, doc_id, ordered, removed)

        await self._transaction(write)

    async def delete(self, document_id: str) -> None:
        """Delete one document by public ID. Missing IDs are a no-op."""
        d = self._document

        async def write(conn: AsyncConnection) -> None:
            doc_id = await conn.scalar(
                select(d.c._id).where(d.c.id == document_id).with_for_update()
            )
            if doc_id is None:
                return
            await self._update_doc_freq(conn, doc_id, set())
            # Positions, term statistics and links cascade from the document.
            await conn.execute(d.delete().where(d.c._id == doc_id))

        await self._transaction(write)

    async def _transaction(
        self, write: Callable[[AsyncConnection], Awaitable[None]]
    ) -> None:
        for attempt in range(3):
            try:
                async with self.engine.begin() as conn:
                    await write(conn)
                return
            except DBAPIError as exc:
                # Replay the whole transaction on deadlock or serialization failure.
                if attempt == 2 or getattr(exc.orig, "sqlstate", None) not in {
                    "40P01",  # deadlock detected
                    "40001",  # serialization failure
                }:
                    raise

    async def _resolve_tokens(
        self, conn: AsyncConnection, tokens: list[str]
    ) -> dict[str, int]:
        if not tokens:
            return {}
        t = self._token
        terms = cast(sorted(set(tokens)), ARRAY(Text))
        await conn.execute(
            pg_insert(t)
            .from_select(["token"], select(func.unnest(terms)))
            .on_conflict_do_nothing(index_elements=[t.c.token])
        )
        # A separate statement sees tokens just committed by concurrent writers.
        rows = await conn.execute(
            select(t.c.token, t.c._id).where(t.c.token == any_(terms))
        )
        return {token: token_id for token, token_id in rows}

    async def _update_doc_freq(
        self, conn: AsyncConnection, doc_id: int, current: set[int]
    ) -> set[int]:
        stats, t = self._term_doc_stats, self._token
        previous = set(
            await conn.scalars(select(stats.c.token_id).where(stats.c.doc_id == doc_id))
        )
        added, removed = current - previous, previous - current
        if added or removed:
            # Both writers lock shared vocabulary rows in the same order.
            changed = t.c._id == any_(cast(list(added | removed), ARRAY(BigInteger)))
            await conn.execute(
                select(t.c._id)
                .where(changed)
                .order_by(t.c._id)
                .with_for_update(key_share=True)  # PostgreSQL FOR NO KEY UPDATE
            )
            is_new = t.c._id == any_(cast(list(added), ARRAY(BigInteger)))
            await conn.execute(
                t.update()
                .where(changed)
                .values(doc_freq=t.c.doc_freq + case((is_new, 1), else_=-1))
            )
        return removed

    async def _replace_terms(
        self, conn: AsyncConnection, doc_id: int, ordered: list[int], removed: set[int]
    ) -> None:
        stats, positions = self._term_doc_stats, self._token_position
        if removed:
            await conn.execute(
                stats.delete().where(
                    stats.c.doc_id == doc_id,
                    stats.c.token_id == any_(cast(list(removed), ARRAY(BigInteger))),
                )
            )
        await conn.execute(positions.delete().where(positions.c.doc_id == doc_id))
        if not ordered:
            return

        occurrences = (
            func.unnest(cast(ordered, ARRAY(BigInteger)))
            .table_valued("token_id", with_ordinality="ordinal")
            .render_derived()
        )
        token_id = occurrences.c.token_id
        insert = pg_insert(stats).from_select(
            ["doc_id", "token_id", "tf"],
            select(literal(doc_id, BigInteger), token_id, func.count())
            .select_from(occurrences)
            .group_by(token_id),
        )
        await conn.execute(
            insert.on_conflict_do_update(
                index_elements=[stats.c.token_id, stats.c.doc_id],
                set_={"tf": insert.excluded.tf},
                where=stats.c.tf != insert.excluded.tf,
            )
        )
        await conn.execute(
            positions.insert().from_select(
                ["doc_id", "token_id", "position"],
                select(
                    literal(doc_id, BigInteger), token_id, occurrences.c.ordinal - 1
                ).select_from(occurrences),
            )
        )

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
                d.c.id.label("doc_id"),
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
                    id=row.doc_id,
                    title=row.doc_title,
                    text=row.doc_full_text,
                    metadata=row.doc_metadata,
                    score=row.score,
                )
                for row in cur
            ]
        return rows

    def _tfidf_statement(
        self,
        tokens: list[str],
        top_k: int,
        where: MetadataFilterTreeNode | None,
    ) -> Select:
        d, t, tds = self._document, self._token, self._term_doc_stats
        # Both vectors use BM25's IDF over the entire corpus, even with a filter.
        stats = (
            select(cast(func.count(), Float).label("total_docs"))
            .select_from(d)
            .cte("stats")
        )
        idf = func.ln(
            (stats.c.total_docs - t.c.doc_freq + 0.5) / (t.c.doc_freq + 0.5) + 1
        )
        terms = (
            select(t.c._id.label("token_id"), t.c.token, idf.label("idf"))
            .select_from(t.join(stats, true()))
            .subquery("terms")
        )

        query = func.unnest(
            bindparam("tokens", tokens, type_=ARRAY(Text))
        ).table_valued("token").render_derived(name="query")
        q_counts = (
            select(query.c.token, cast(func.count(), Float).label("tf"))
            .group_by(query.c.token)
            .cte("q_counts")
        )
        weights = (
            select(
                terms.c.token_id,
                terms.c.idf,
                (q_counts.c.tf * terms.c.idf).label("weight"),
            )
            .select_from(q_counts.join(terms, terms.c.token == q_counts.c.token))
            .cte("q_weights")
        )
        query_norm = select(
            func.sqrt(func.sum(func.power(weights.c.weight, 2))).label("norm")
        ).cte("query_norm")

        matches = (
            select(
                tds.c.doc_id,
                func.sum(tds.c.tf * weights.c.idf * weights.c.weight).label("dot_product"),
            )
            .select_from(tds.join(weights, tds.c.token_id == weights.c.token_id))
            .where(tds.c.tf > 0)
            .group_by(tds.c.doc_id)
        )
        if where is not None:
            matches = matches.join(d, d.c._id == tds.c.doc_id).where(
                compile_metadata_filter(where, d.c.metadata)
            )
        matches = matches.cte("dot_products")

        # Include every term in a matching document, even terms absent from the query.
        doc_norms = (
            select(
                tds.c.doc_id,
                func.sqrt(func.sum(func.power(tds.c.tf * terms.c.idf, 2))).label("norm"),
            )
            .select_from(
                tds.join(matches, matches.c.doc_id == tds.c.doc_id)
                .join(terms, terms.c.token_id == tds.c.token_id)
            )
            .where(tds.c.tf > 0)
            .group_by(tds.c.doc_id)
            .cte("doc_norms")
        )
        score = cast(
            matches.c.dot_product / func.nullif(doc_norms.c.norm * query_norm.c.norm, 0),
            Float,
        ).label("score")
        return (
            select(
                d.c.title.label("doc_title"),
                d.c.full_text.label("doc_full_text"),
                d.c.id.label("doc_id"),
                d.c.metadata.label("doc_metadata"),
                score,
            )
            .select_from(
                matches.join(d, d.c._id == matches.c.doc_id)
                .join(doc_norms, doc_norms.c.doc_id == matches.c.doc_id)
                .join(query_norm, true())
            )
            .order_by(score.desc())
            .limit(top_k)
        )

    async def retrieve_tfidf(
        self,
        tokens: list[str],
        top_k: int,
        where: MetadataFilterTreeNode | None = None,
    ) -> list[Document]:
        async with self.engine.connect() as conn:
            cur = await conn.execute(self._tfidf_statement(tokens, top_k, where))
            rows = [
                Document(
                    id=row.doc_id,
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
        """Return indexed documents by decreasing cosine similarity."""
        embedding = self.config.require_embedding()
        if len(query_embedding) != embedding.dim:
            raise ValueError(f"Expected a query embedding of dimension {embedding.dim}")

        # Bind a standard Postgres array, then cast on the server. This works
        # whether or not the borrowed engine has custom pgvector codecs.
        async with self.engine.connect() as conn:
            vector_schema = self._vector_schema
            query_vector = cast(
                bindparam("query_embedding", type_=ARRAY(Float)),
                self._document.c.embedding.type,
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
                    self._document.c.id.label("doc_id"),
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
                    id=row.doc_id,
                    title=row.doc_title,
                    text=row.doc_full_text,
                    metadata=row.doc_metadata,
                    score=1 - row.distance,
                )
                for row in rows
            ]


__all__ = [
    "EmbeddingConfig",
    "IndexConfig",
    "PostgresIndex",
]
