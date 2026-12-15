import math
import random
import unittest
from uuid import uuid4

from sqlalchemy import event, inspect, text
from sqlalchemy.exc import IntegrityError, ProgrammingError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.schema import DropSchema

from sherloque.config import get_settings
from sherloque.document import Document
from sherloque.index import EmbeddingConfig, IndexConfig, PostgresIndex
from sherloque.metadata_filtering import parse_metadata_filter
from sherloque.retrieve import reciprocal_rank_fusion
from tests.database import EMBED_DIM, HYBRID


class PostgresIndexValidationTests(unittest.IsolatedAsyncioTestCase):
    def test_config_is_validated_and_immutable(self):
        for model, dim in [(" ", 2), ("custom", 0), ("custom", 2001)]:
            with self.subTest(model=model, dim=dim), self.assertRaises(ValueError):
                EmbeddingConfig(model=model, dim=dim, normalize=True)
        config = IndexConfig(embedding=EmbeddingConfig(model="custom", dim=2, normalize=True))
        with self.assertRaises(ValueError):
            config.embedding.dim = 3
        with self.assertRaises(ValueError):
            config.embedding = None

    async def test_rejects_schema_names_postgres_cannot_preserve(self) -> None:
        for schema in ("", "bad\x00name", "a" * 64, "é" * 32):
            with self.subTest(schema=schema), self.assertRaises(ValueError):
                await PostgresIndex.create(None, schema, HYBRID)
            with self.assertRaises(ValueError):
                await PostgresIndex.open(None, schema)


class PostgresIndexIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        try:
            database_url = get_settings().engine_async_str
        except ValueError:
            self.skipTest("test database is not configured")
        self.engine = create_async_engine(database_url)
        self.schemas = [f"sherloque_index_test_{uuid4().hex}"]

    async def create_index(self):
        self.index = await PostgresIndex.create(self.engine, self.schemas[0], HYBRID)

    async def asyncTearDown(self) -> None:
        if not hasattr(self, "engine"):
            return
        try:
            async with self.engine.begin() as connection:
                for schema in self.schemas:
                    await connection.execute(
                        DropSchema(schema, cascade=True, if_exists=True)
                    )
        finally:
            await self.engine.dispose()

    async def test_creates_lexical_and_vector_structures(self) -> None:
        await self.create_index()

        async with self.engine.connect() as connection:
            tables = await connection.run_sync(
                lambda conn: inspect(conn).get_table_names(schema=self.index.schema)
            )
            self.assertEqual(
                set(tables),
                {"index_config", "document", "token", "token_position", "term_doc_stats", "link"},
            )
            columns = await connection.run_sync(
                lambda conn: inspect(conn).get_columns("document", schema=self.index.schema)
            )
            norm = next(column for column in columns if column["name"] == "tfidf_norm")
            self.assertFalse(norm["nullable"])
            self.assertEqual((await connection.execute(
                self.index._document.insert().values(
                    id="empty", full_text="Empty", title="Default norm", len=0
                ).returning(self.index._document.c.tfidf_norm)
            )).scalar_one(), 0.0)
            columns = await connection.run_sync(
                lambda conn: inspect(conn).get_columns("token", schema=self.index.schema)
            )
            idf = next(column for column in columns if column["name"] == "idf")
            self.assertFalse(idf["nullable"])
            self.assertEqual((await connection.execute(
                self.index._token.insert().values(token="unused")
                .returning(self.index._token.c.idf)
            )).scalar_one(), 0.0)
            embedding = (
                await connection.execute(
                    text("""
                        SELECT t.typname, a.atttypmod AS dimensions
                        FROM pg_attribute a
                        JOIN pg_class c ON c.oid = a.attrelid
                        JOIN pg_namespace n ON n.oid = c.relnamespace
                        JOIN pg_type t ON t.oid = a.atttypid
                        WHERE n.nspname = :schema
                          AND c.relname = 'document'
                          AND a.attname = 'embedding'
                    """),
                    {"schema": self.index.schema},
                )
            ).one()
            self.assertEqual(embedding.typname, "vector")
            self.assertEqual(embedding.dimensions, 768)
            indexes = (
                await connection.execute(
                    text("""
                        SELECT indexname, indexdef
                        FROM pg_indexes
                        WHERE schemaname = :schema
                    """),
                    {"schema": self.index.schema},
                )
            ).all()
            definitions = {row.indexname: row.indexdef for row in indexes}
            self.assertIn("USING hnsw", definitions["document_embedding_hnsw"])
            self.assertIn("vector_cosine_ops", definitions["document_embedding_hnsw"])
            self.assertIn("term_doc_stats_token_id_idx", definitions)
            self.assertIn("token_position_doc_id_idx", definitions)

    async def test_bm25_uses_the_index_schema(self) -> None:
        await self.create_index()

        # The engine's search_path does not contain this index's schema.
        self.assertEqual(await self.index.retrieve_bm25(["word"], 1.5, 0.75, 10), [])

    async def test_document_id_is_required_and_unique(self) -> None:
        await self.create_index()
        document = Document(text="Untitled")
        insert = self.index._document.insert().values(full_text=document.text, len=1)
        async with self.engine.begin() as connection:
            await connection.execute(insert.values(id=document.id))

        with self.assertRaises(IntegrityError):
            async with self.engine.begin() as connection:
                await connection.execute(insert)
        with self.assertRaises(IntegrityError):
            async with self.engine.begin() as connection:
                await connection.execute(insert.values(id=document.id, full_text="Different"))

    async def test_retrieval_is_isolated_from_the_connection_search_path(self) -> None:
        # Quotes and a bind-like colon must remain literal identifier characters.
        schema = f':literal "{uuid4().hex}'
        self.schemas.append(schema)
        await self.create_index()
        other = await PostgresIndex.create(self.engine, schema, HYBRID)
        query_vector = [1.0] + [0.0] * (EMBED_DIM - 1)

        for index, title in ((self.index, "First index"), (other, "Second index")):
            async with self.engine.begin() as connection:
                doc_id = (
                    await connection.execute(
                        index._document.insert().values(
                            id=f"doc/{title}", full_text="word", title=title, len=1,
                            embedding=query_vector, tfidf_norm=math.log(2),
                        ).returning(index._document.c._id)
                    )
                ).scalar_one()
                token_id = (
                    await connection.execute(
                        index._token.insert().values(token="word", doc_freq=1, idf=math.log(2))
                        .returning(index._token.c._id)
                    )
                ).scalar_one()
                await connection.execute(
                    index._term_doc_stats.insert().values(
                        doc_id=doc_id, token_id=token_id, tf=1
                    )
                )
                await connection.execute(
                    index._document.insert().values(
                        id="unrelated", full_text="unrelated", title="Unrelated", len=1
                    )
                )

        async with self.engine.begin() as connection:
            quote = connection.dialect.identifier_preparer.quote_identifier
            search_path = f"{quote(other.schema)}, public"
            await connection.execute(
                text("SELECT set_config('search_path', :path, false)"),
                {"path": search_path},
            )

        for index, title in ((self.index, "First index"), (other, "Second index")):
            lexical = await index.retrieve_bm25(["word"], 1.5, 0.75, 10)
            tfidf = await index.retrieve_tfidf(["word"], 10)
            dense = await index.retrieve_vector(query_vector, 10)
            self.assertEqual([row.title for row in lexical], [title])
            self.assertAlmostEqual(lexical[0].score, math.log(2))
            self.assertEqual([row.title for row in tfidf], [title])
            self.assertAlmostEqual(tfidf[0].score, 1.0)
            self.assertEqual(tfidf[0].id, lexical[0].id)
            self.assertEqual([row.title for row in dense], [title])
            self.assertAlmostEqual(dense[0].score, 1.0)
            self.assertIsInstance(lexical[0], Document)
            self.assertIsInstance(dense[0], Document)
            self.assertEqual(lexical[0].text, "word")
            self.assertEqual(dense[0].text, "word")
            self.assertEqual(lexical[0].id, f"doc/{title}")
            self.assertEqual(dense[0].id, f"doc/{title}")
            repeated_lexical = await index.retrieve_bm25(["word"], 1.5, 0.75, 10)
            repeated_dense = await index.retrieve_vector(query_vector, 10)
            self.assertEqual(repeated_lexical[0].id, lexical[0].id)
            self.assertEqual(repeated_dense[0].id, dense[0].id)
            fused = reciprocal_rank_fusion([lexical, tfidf, dense])
            self.assertEqual(len(fused), 1)
            self.assertAlmostEqual(fused[0].score, 3 / 61)
            self.assertEqual(await index.retrieve_bm25([], 1.5, 0.75, 10), [])
            self.assertEqual(await index.retrieve_vector(query_vector, 0), [])

        async with self.engine.connect() as connection:
            self.assertEqual(
                (await connection.execute(text("SHOW search_path"))).scalar_one(),
                search_path,
            )

    async def test_retrieval_applies_metadata_filter(self) -> None:
        await self.create_index()
        query_vector = [1.0] + [0.0] * (EMBED_DIM - 1)
        documents = {
            "English book": {"lang": "en", "pages": 300},
            "German book": {"lang": "de", "pages": 120},
            "No metadata": None,
        }
        async with self.engine.begin() as connection:
            token_id = (
                await connection.execute(
                    self.index._token.insert().values(token="word", doc_freq=3, idf=math.log(4 / 3.5))
                    .returning(self.index._token.c._id)
                )
            ).scalar_one()
            for title, metadata in documents.items():
                doc_id = (
                    await connection.execute(
                        self.index._document.insert().values(
                            id=f"doc/{title}", full_text="word", title=title, len=1,
                            embedding=query_vector, metadata=metadata, tfidf_norm=math.log(4 / 3.5),
                        ).returning(self.index._document.c._id)
                    )
                ).scalar_one()
                await connection.execute(
                    self.index._term_doc_stats.insert().values(
                        doc_id=doc_id, token_id=token_id, tf=1
                    )
                )

        unfiltered = await self.index.retrieve_bm25(["word"], 1.5, 0.75, 10)
        cases = {
            "eq": ({"lang": "en"}, {"English book"}),
            "ordering": ({"pages": {"$lt": 200}}, {"German book"}),
            "or": ({"$or": [{"lang": "en"}, {"pages": 120}]}, {"English book", "German book"}),
            "no match": ({"lang": "fr"}, set()),
        }
        for name, (where, expected) in cases.items():
            tree = parse_metadata_filter(where)
            with self.subTest(name, where=where):
                lexical = await self.index.retrieve_bm25(["word"], 1.5, 0.75, 10, where=tree)
                tfidf = await self.index.retrieve_tfidf(["word"], 10, where=tree)
                self.assertEqual({row.title for row in tfidf}, expected)
                dense = await self.index.retrieve_vector(query_vector, 10, where=tree)
                self.assertEqual({row.title for row in lexical}, expected)
                self.assertEqual({row.title for row in dense}, expected)
                # Filtering must not change how rare "word" looks to BM25.
                for row in lexical:
                    self.assertAlmostEqual(row.score, unfiltered[0].score)
                for row in lexical + tfidf + dense:
                    self.assertEqual(row.metadata, documents[row.title])

        # A document without metadata comes back with metadata=None.
        untagged = [row for row in unfiltered if row.title == "No metadata"]
        self.assertEqual(len(untagged), 1)
        self.assertIsNone(untagged[0].metadata)

    async def test_filtered_vector_search_returns_every_match(self) -> None:
        """HNSW must keep searching when the filter rejects its candidates.

        200 documents, only 5 of them German. With a 10-candidate HNSW
        shortlist, a plain index scan finds few or none of the 5.
        """
        # Force the HNSW plan and a small shortlist on every connection, so
        # the planner can't sidestep the problem with an exact scan.
        engine = create_async_engine(
            get_settings().engine_async_str,
            connect_args={"server_settings": {
                "enable_seqscan": "off",
                "enable_bitmapscan": "off",
                "hnsw.ef_search": "10",
            }},
        )
        self.addAsyncCleanup(engine.dispose)
        index = await PostgresIndex.create(engine, self.schemas[0], HYBRID)

        rng = random.Random(0)

        def unit_vector() -> list[float]:
            v = [rng.gauss(0, 1) for _ in range(EMBED_DIM)]
            norm = math.sqrt(sum(x * x for x in v))
            return [x / norm for x in v]

        german = set(rng.sample(range(200), 5))
        async with engine.begin() as connection:
            await connection.execute(
                index._document.insert(),
                [
                    {
                        "id": f"doc/{i}", "full_text": f"doc {i}", "title": f"doc {i}", "len": 2,
                        "embedding": unit_vector(),
                        "metadata": {"lang": "de" if i in german else "en"},
                    }
                    for i in range(200)
                ],
            )
        query_vector = unit_vector()
        where = parse_metadata_filter({"lang": "de"})

        # Control: without iterative scans the setup really loses matches.
        # If this fails, the test no longer reproduces the problem.
        async with engine.connect() as connection:
            vector_schema = index._vector_schema
            plain = await connection.execute(
                text(f"""
                    SELECT count(*) FROM (
                        SELECT _id FROM {index.schema}.document
                        WHERE metadata @> '{{"lang": "de"}}'
                        ORDER BY embedding OPERATOR({vector_schema}.<=>)
                            CAST(CAST(:q AS float8[]) AS {vector_schema}.vector)
                        LIMIT 5
                    ) AS hits
                """),
                {"q": query_vector},
            )
            self.assertLess(plain.scalar_one(), 5)

        rows = await index.retrieve_vector(query_vector, top_k=5, where=where)
        self.assertEqual({row.title for row in rows}, {f"doc {i}" for i in german})
        # relaxed_order can hand rows back out of distance order; callers
        # (rank fusion) rely on position, so the result must be re-sorted.
        scores = [row.score for row in rows]
        self.assertEqual(scores, sorted(scores, reverse=True))

        # SET LOCAL must not leak into the next query on a pooled connection.
        async with engine.connect() as connection:
            setting = await connection.execute(text("SHOW hnsw.iterative_scan"))
            self.assertEqual(setting.scalar_one(), "off")

    async def test_open_preserves_data_without_repairing_missing_indexes(self) -> None:
        await self.create_index()
        async with self.engine.begin() as connection:
            await connection.execute(
                self.index._document.insert().values(
                    id="existing", full_text="Existing document", title="Existing", len=2
                )
            )
            await connection.run_sync(
                lambda conn: next(
                    index for index in self.index._document.indexes
                    if index.name == "document_title_idx"
                ).drop(conn)
            )

        with self.assertRaises(ProgrammingError):
            await PostgresIndex.create(self.engine, self.index.schema, IndexConfig())
        self.index = await PostgresIndex.open(self.engine, self.index.schema)
        self.assertEqual(self.index.config, HYBRID)

        async with self.engine.connect() as connection:
            self.assertEqual(
                (await connection.execute(self.index._document.select())).one().full_text,
                "Existing document",
            )
            indexes = await connection.run_sync(
                lambda conn: inspect(conn).get_indexes(
                    "document", schema=self.index.schema
                )
            )
            self.assertNotIn("document_title_idx", {index["name"] for index in indexes})

    async def test_foreign_keys_and_constraints_are_enforced(self) -> None:
        await self.create_index()
        async with self.engine.begin() as connection:
            doc_id = (
                await connection.execute(
                    self.index._document.insert().values(
                        id="word", full_text="Word", title="Title", len=1
                    ).returning(self.index._document.c._id)
                )
            ).scalar_one()
            token_id = (
                await connection.execute(
                    self.index._token.insert().values(token="word", doc_freq=1)
                    .returning(self.index._token.c._id)
                )
            ).scalar_one()
            await connection.execute(
                self.index._term_doc_stats.insert().values(
                    doc_id=doc_id, token_id=token_id, tf=1
                )
            )
            await connection.execute(
                self.index._token_position.insert().values(
                    doc_id=doc_id, token_id=token_id, position=0
                )
            )
            await connection.execute(
                self.index._document.delete().where(self.index._document.c._id == doc_id)
            )
            self.assertEqual(
                (await connection.execute(self.index._term_doc_stats.select())).all(), []
            )
            self.assertEqual(
                (await connection.execute(self.index._token_position.select())).all(), []
            )

        with self.assertRaises(IntegrityError):
            async with self.engine.begin() as connection:
                await connection.execute(
                    self.index._token.insert().values(token="invalid", doc_freq=-1)
                )
        with self.assertRaises(IntegrityError):
            async with self.engine.begin() as connection:
                await connection.execute(
                    self.index._token.insert().values(token="invalid", doc_freq=1, idf=-1)
                )
        with self.assertRaises(IntegrityError):
            async with self.engine.begin() as connection:
                await connection.execute(
                    self.index._document.insert().values(
                        id="invalid", full_text="Invalid norm", title="Invalid", len=2, tfidf_norm=-1
                    )
                )

    async def test_indexes_in_different_schemas_are_isolated(self) -> None:
        self.schemas.append(f"sherloque_index_test_{uuid4().hex}")
        other = await PostgresIndex.create(self.engine, self.schemas[-1], IndexConfig())
        await self.create_index()

        async with self.engine.begin() as connection:
            await connection.execute(
                self.index._document.insert().values(id="one", full_text="Only here", title="One", len=2)
            )
            self.assertEqual((await connection.execute(other._document.select())).all(), [])

    async def test_quoted_schema_names_are_literal_identifiers(self) -> None:
        schema = f'index"; -- {uuid4().hex}'
        self.schemas.append(schema)
        await PostgresIndex.create(self.engine, schema, HYBRID)
        await PostgresIndex.open(self.engine, schema)

        async with self.engine.connect() as connection:
            tables = await connection.run_sync(
                lambda conn: inspect(conn).get_table_names(schema=schema)
            )
        self.assertIn("document", tables)

    async def test_search_path_and_borrowed_engine_are_preserved(self) -> None:
        async with self.engine.connect() as connection:
            before = (await connection.execute(text("SHOW search_path"))).scalar_one()
        original_pool = self.engine.pool

        await self.create_index()

        async with self.engine.connect() as connection:
            after = (await connection.execute(text("SHOW search_path"))).scalar_one()
            self.assertEqual((await connection.execute(text("SELECT 1"))).scalar_one(), 1)
        self.assertEqual(before, after)
        self.assertIs(self.engine.pool, original_pool)

    async def test_vector_operations_never_set_search_path(self) -> None:
        statements = []

        def capture(conn, cursor, statement, parameters, context, executemany):
            statements.append(statement.lower())

        event.listen(self.engine.sync_engine, "before_cursor_execute", capture)
        try:
            await self.create_index()
            vector = [1.0] + [0.0] * (EMBED_DIM - 1)
            self.assertEqual(await self.index.retrieve_vector(vector, 10), [])
        finally:
            event.remove(self.engine.sync_engine, "before_cursor_execute", capture)

        for statement in statements:
            self.assertNotIn("set_config", statement)
            self.assertNotRegex(statement, r"\bset\s+(?:(?:local|session)\s+)?search_path\b")

    async def test_qualified_vector_operator_can_use_hnsw_index(self) -> None:
        await self.create_index()
        queries = []

        def capture(conn, cursor, statement, parameters, context, executemany):
            if "OPERATOR(" in statement:
                queries.append((statement, parameters))

        event.listen(self.engine.sync_engine, "before_cursor_execute", capture)
        try:
            vector = [1.0] + [0.0] * (EMBED_DIM - 1)
            await self.index.retrieve_vector(vector, 10)
        finally:
            event.remove(self.engine.sync_engine, "before_cursor_execute", capture)

        statement, parameters = queries[0]
        async with self.engine.begin() as connection:
            await connection.execute(text("SET LOCAL enable_seqscan = off"))
            plan = (
                await connection.exec_driver_sql(
                    "EXPLAIN (FORMAT JSON) " + statement, parameters
                )
            ).scalar_one()[0]["Plan"]

        nodes = [plan]
        while nodes:
            node = nodes.pop()
            if node.get("Index Name") == "document_embedding_hnsw":
                break
            nodes.extend(node.get("Plans", []))
        else:
            self.fail(f"Qualified vector query could not use the HNSW index: {plan}")

    async def test_failed_creation_rolls_back_schema_and_tables(self) -> None:
        def fail_after_document(conn, cursor, statement, parameters, context, executemany):
            if statement.lstrip().startswith("CREATE TABLE") and ".token (" in statement:
                raise RuntimeError("Simulated DDL failure")

        event.listen(self.engine.sync_engine, "before_cursor_execute", fail_after_document)
        try:
            with self.assertRaisesRegex(RuntimeError, "Simulated DDL failure"):
                await self.create_index()
        finally:
            event.remove(self.engine.sync_engine, "before_cursor_execute", fail_after_document)

        async with self.engine.connect() as connection:
            schemas = await connection.run_sync(lambda conn: inspect(conn).get_schema_names())
        self.assertNotIn(self.schemas[0], schemas)
        await self.create_index()

    async def test_lexical_index_has_nullable_vector_but_no_vector_search(self):
        schema = self.schemas[0]
        await PostgresIndex.create(self.engine, schema, IndexConfig())
        index = await PostgresIndex.open(self.engine, schema)
        self.assertFalse(index.config.embeddings_enabled)
        async with self.engine.begin() as conn:
            await conn.execute(index._document.insert().values(id="doc-a", title="a", full_text="a", len=1))
            indexes = await conn.run_sync(
                lambda c: inspect(c).get_indexes("document", schema=schema)
            )
            self.assertNotIn("document_embedding_hnsw", {i["name"] for i in indexes})
        with self.assertRaisesRegex(ValueError, "embeddings enabled"):
            await index.retrieve_vector([1.0], 1)

    async def test_reopen_custom_config_on_fresh_engine(self):
        config = IndexConfig(embedding=EmbeddingConfig(model="custom", dim=2, normalize=False))
        index = await PostgresIndex.create(self.engine, self.schemas[0], config)
        async with self.engine.begin() as conn:
            await conn.execute(index._document.insert().values(
                id="doc-a", title="a", full_text="a", len=1, embedding=[1, 0]
            ))
        engine = create_async_engine(get_settings().engine_async_str)
        self.addAsyncCleanup(engine.dispose)
        opened = await PostgresIndex.open(engine, index.schema)
        self.assertEqual(opened.config, config)
        self.assertEqual((await opened.retrieve_vector([1, 0], 1))[0].title, "a")
        with self.assertRaisesRegex(ValueError, "dimension"):
            await opened.retrieve_vector([1], 1)

    async def test_missing_or_unrelated_schema(self):
        schema = self.schemas[0]
        with self.assertRaises(ValueError):
            await PostgresIndex.open(self.engine, schema)
        async with self.engine.begin() as conn:
            await conn.execute(text(f"CREATE SCHEMA {schema}"))
        with self.assertRaises(ValueError):
            await PostgresIndex.open(self.engine, schema)
        with self.assertRaises(ProgrammingError):
            await self.create_index()

    async def test_config_is_a_single_valid_row(self):
        await self.create_index()
        table = self.index._index_config
        with self.assertRaises(IntegrityError):
            async with self.engine.begin() as conn:
                await conn.execute(table.insert().values(singleton=False, config={}))
        async with self.engine.begin() as conn:
            await conn.execute(table.update().values(config={"embedding": {"dim": -1}}))
        with self.assertRaises(ValueError):
            await PostgresIndex.open(self.engine, self.index.schema)
        async with self.engine.begin() as conn:
            await conn.execute(table.delete())
        with self.assertRaisesRegex(ValueError, "exactly one"):
            await PostgresIndex.open(self.engine, self.index.schema)

    async def test_open_rejects_mismatched_dimensions_and_missing_tables(self):
        await self.create_index()
        table = self.index._index_config
        async with self.engine.begin() as conn:
            await conn.execute(table.update().values(config={
                "embedding": {"model": "custom", "dim": 2, "normalize": False}
            }))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            await PostgresIndex.open(self.engine, self.index.schema)
        async with self.engine.begin() as conn:
            await conn.execute(table.update().values(config=HYBRID.model_dump()))
            await conn.run_sync(self.index._link.drop)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            await PostgresIndex.open(self.engine, self.index.schema)
