from collections import Counter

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
    bindparam,
    cast,
    func,
    inspect,
    select,
    text,
    true,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, insert as pg_insert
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


class _LexicalTables:
    def __init__(self, metadata: MetaData):
        self.document = Table(
            "document",
            metadata,
            Column("_id", BigInteger, primary_key=True),
            Column("id", Text, nullable=False, unique=True),
            Column("full_text", Text, nullable=False),
            Column("url", Text),
            Column("title", Text),
            Column("len", Integer, nullable=False),
            Column("tfidf_norm", Float, nullable=False, server_default="0"),
            CheckConstraint("len >= 0"),
            CheckConstraint("tfidf_norm >= 0"),
        )
        self.token = Table(
            "token",
            metadata,
            Column("_id", BigInteger, primary_key=True),
            Column("token", Text, nullable=False, unique=True),
            Column("doc_freq", BigInteger, nullable=False, server_default="0"),
            Column("idf", Float, nullable=False, server_default="0"),
            CheckConstraint("doc_freq >= 0"),
            CheckConstraint("idf >= 0"),
        )
        self.token_position = Table(
            "token_position",
            metadata,
            Column("_id", BigInteger, primary_key=True),
            Column(
                "doc_id",
                BigInteger,
                ForeignKey(self.document.c._id, ondelete="CASCADE"),
                nullable=False,
            ),
            Column(
                "token_id",
                BigInteger,
                ForeignKey(self.token.c._id, ondelete="CASCADE"),
                nullable=False,
            ),
            Column("position", Integer, nullable=False),
            CheckConstraint("position >= 0"),
            UniqueConstraint("doc_id", "token_id", "position"),
        )
        self.term_doc_stats = Table(
            "term_doc_stats",
            metadata,
            Column("_id", BigInteger, primary_key=True),
            Column(
                "token_id",
                BigInteger,
                ForeignKey(self.token.c._id, ondelete="CASCADE"),
                nullable=False,
            ),
            Column(
                "doc_id",
                BigInteger,
                ForeignKey(self.document.c._id, ondelete="CASCADE"),
                nullable=False,
            ),
            Column("tf", BigInteger, nullable=False),
            CheckConstraint("tf >= 0"),
            UniqueConstraint("token_id", "doc_id"),
        )


# Writers use the connection's search path. Readers bind the same tables to an index schema.
_writer = _LexicalTables(MetaData())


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
        tables = _LexicalTables(self._metadata)
        self._document = tables.document
        self._document.append_column(Column("embedding", _SchemaVector(dim, vector_schema)))
        self._document.append_column(Column("metadata", JSONB))
        self._token = tables.token
        self._token_position = tables.token_position
        self._term_doc_stats = tables.term_doc_stats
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
            index = cls(engine, schema, config, vector_schema=vector_schema)
            await connection.run_sync(index._metadata.create_all, checkfirst=False)
            await connection.execute(
                index._index_config.insert().values(
                    config=config.model_dump(mode="json")
                )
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

    @classmethod
    async def insert_document(
        cls, conn: AsyncConnection, url: str, text: str, title: str | None = None
    ) -> int:
        """Index a new URL or return its existing row ID. Use one writer per index."""
        d = _writer.document
        existing_id = await conn.scalar(select(d.c._id).where(d.c.url == url))
        if existing_id is not None:
            return existing_id

        document = Document(text=text, title=title)
        tokens = preprocess_text(text)
        result = await conn.execute(
            d.insert().values(
                id=document.id,
                full_text=document.text,
                url=url,
                title=document.title,
                len=len(tokens),
            )
        )
        doc_id = result.inserted_primary_key[0]
        if tokens:
            await cls._insert_terms(conn, doc_id, tokens)
        await cls.refresh(conn)
        return doc_id

    @staticmethod
    async def _insert_terms(conn: AsyncConnection, doc_id: int, tokens: list[str]) -> None:
        t = _writer.token
        # Each document contributes once per distinct term.
        counts = Counter(tokens)
        rows = await conn.execute(
            pg_insert(t)
            .on_conflict_do_update(
                index_elements=[t.c.token], set_={"doc_freq": t.c.doc_freq + 1}
            )
            .returning(t.c.token, t.c._id),
            [{"token": token, "doc_freq": 1} for token in counts],
        )
        token_ids = dict(rows.all())
        await conn.execute(
            _writer.token_position.insert(),
            [
                {"doc_id": doc_id, "token_id": token_ids[token], "position": position}
                for position, token in enumerate(tokens)
            ],
        )
        await conn.execute(
            _writer.term_doc_stats.insert(),
            [
                {"doc_id": doc_id, "token_id": token_ids[token], "tf": tf}
                for token, tf in counts.items()
            ],
        )

    @staticmethod
    async def refresh(conn: AsyncConnection) -> None:
        """Recompute derived index values in the caller's transaction."""
        d, t, tds = _writer.document, _writer.token, _writer.term_doc_stats
        total_docs = select(func.count()).select_from(d).scalar_subquery()
        idf = func.ln(
            (total_docs - t.c.doc_freq + 0.5) / (t.c.doc_freq + 0.5) + 1
        )
        await conn.execute(t.update().values(idf=idf))

        weight = tds.c.tf * t.c.idf
        norm = func.sqrt(func.sum(func.power(weight, 2)))
        norms = (
            select(
                d.c._id.label("doc_id"),
                func.coalesce(norm, 0.0).label("norm"),
            )
            .select_from(
                d.outerjoin(tds, (tds.c.doc_id == d.c._id) & (tds.c.tf > 0))
                .outerjoin(t, (t.c._id == tds.c.token_id) & (t.c.doc_freq > 0))
            )
            .group_by(d.c._id)
            .cte("norms")
        )
        await conn.execute(
            d.update().where(d.c._id == norms.c.doc_id).values(tfidf_norm=norms.c.norm)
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
            select(t.c._id.label("token_id"), t.c.idf)
            .where(t.c.token.in_(tokens))
            .cte("q_tokens")
        )
        # Corpus statistics stay unfiltered: a metadata filter narrows which
        # documents are returned, not how rare a term is.
        stats = select(
            cast(func.avg(d.c.len), Float).label("avgdl"),
        ).cte("stats")

        tf = (tds.c.tf * (k1_ + 1)) / (
            tds.c.tf + k1_ * (1 - b_ + b_ * d.c.len / stats.c.avgdl)
        )
        score = cast(func.sum(q_tokens.c.idf * tf), Float).label("score")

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
                t.c._id.label("token_id"),
                t.c.idf,
                (q_counts.c.tf * t.c.idf).label("weight"),
            )
            .select_from(q_counts.join(t, t.c.token == q_counts.c.token))
            .cte("q_weights")
        )
        matches = (
            select(
                tds.c.doc_id,
                func.sum(tds.c.tf * weights.c.idf * weights.c.weight).label("dot_product"),
            )
            .select_from(tds.join(weights, tds.c.token_id == weights.c.token_id))
            .where(tds.c.tf > 0)
            .group_by(tds.c.doc_id)
            .cte("dot_products")
        )
        query_norm = select(
            func.sqrt(func.sum(func.power(weights.c.weight, 2))).label("norm")
        ).cte("query_norm")
        score = cast(
            matches.c.dot_product / func.nullif(d.c.tfidf_norm * query_norm.c.norm, 0),
            Float,
        ).label("score")
        statement = (
            select(
                d.c.title.label("doc_title"),
                d.c.full_text.label("doc_full_text"),
                d.c.id.label("doc_id"),
                d.c.metadata.label("doc_metadata"),
                score,
            )
            .select_from(
                matches.join(d, d.c._id == matches.c.doc_id).join(query_norm, true())
            )
            .order_by(score.desc())
            .limit(top_k)
        )
        if where is not None:
            statement = statement.where(compile_metadata_filter(where, d.c.metadata))
        return statement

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
