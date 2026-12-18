import asyncio
from collections import Counter

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from sherloque import Document, IndexConfig, Sherloque
from tests.database import EMBED_DIM, DatabaseTestCase


class LexicalIngestionTests(DatabaseTestCase):
    config = IndexConfig()

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.search = await Sherloque.from_settings(schema=self.schema, engine=self.engine)

    async def assert_index(self, expected: dict[str, list[str]]) -> None:
        """Check every stored position, frequency and length against expected tokens."""
        async with self.engine.connect() as conn:
            lengths = await conn.execute(text("SELECT id, len FROM document"))
            self.assertEqual(dict(lengths.all()), {k: len(v) for k, v in expected.items()})
            positions = await conn.execute(text("""
                SELECT d.id, p.position, t.token FROM token_position p
                JOIN document d ON d._id = p.doc_id JOIN token t ON t._id = p.token_id
            """))
            self.assertCountEqual(positions.all(), [
                (key, i, token) for key, tokens in expected.items()
                for i, token in enumerate(tokens)
            ])
            stats = await conn.execute(text("""
                SELECT d.id, t.token, s.tf FROM term_doc_stats s
                JOIN document d ON d._id = s.doc_id JOIN token t ON t._id = s.token_id
            """))
            self.assertCountEqual(stats.all(), [
                (key, token, count) for key, tokens in expected.items()
                for token, count in Counter(tokens).items()
            ])
            freqs = dict((await conn.execute(text("SELECT token, doc_freq FROM token"))).all())
            counts = Counter(token for tokens in expected.values() for token in set(tokens))
            self.assertEqual(freqs, {token: counts[token] for token in freqs.keys() | counts.keys()})

    async def test_insert_repeat_and_replace(self):
        doc = Document(text="Apples, banana banana orange!", title="Fruit", metadata={"v": 1})
        await self.search.upsert(doc)
        await self.search.upsert(doc)
        await self.assert_index({doc.id: ["apple", "banana", "banana", "orange"]})
        result, = await self.search.search(query="APPLES", limit=1, where={"v": 1})
        self.assertEqual((result.id, result.title, result.text), (doc.id, "Fruit", doc.text))

        await self.search.upsert(Document(id=doc.id, text="apple apple banana mango"))
        await self.assert_index({doc.id: ["apple", "apple", "banana", "mango"]})
        self.assertEqual(await self.search.search(query="orange", limit=1), [])
        result, = await self.search.search(query="mango", limit=1)
        self.assertEqual(result.id, doc.id)
        self.assertIsNone(result.metadata)
        self.assertIsNone(result.title)

        await self.search.upsert(Document(id=doc.id, text="red blue"))
        await self.assert_index({doc.id: ["red", "blue"]})
        self.assertEqual(await self.search.search(query="apple", limit=1), [])

    async def test_empty_and_punctuation_only_documents(self):
        for body, tokens in [("", []), ("cat", ["cat"]), ("!!!", []), ("dog", ["dog"])]:
            await self.index.upsert(Document(id="a", text=body))
            await self.assert_index({"a": tokens})
            if not tokens:
                self.assertEqual(await self.search.search(query="cat", limit=5), [])

    async def test_shared_terms_links_and_idempotent_delete(self):
        await self.search.upsert(Document(id="a", text="cat dog dog"))
        await self.search.upsert(Document(id="b", text="cat cat"))
        async with self.engine.begin() as conn:
            await conn.execute(text("""
                INSERT INTO link (from_doc_id, to_doc_id)
                SELECT a._id, b._id FROM document a CROSS JOIN document b WHERE a.id <> b.id
            """))
        await self.search.upsert(Document(id="a", text="cat cat dog"))
        await self.assert_index({"a": ["cat", "cat", "dog"], "b": ["cat", "cat"]})
        async with self.engine.connect() as conn:
            self.assertEqual(await conn.scalar(text("SELECT count(*) FROM link")), 2)
        await self.search.delete("missing")
        await self.search.delete("a")
        await self.search.delete("a")
        await self.assert_index({"b": ["cat", "cat"]})
        async with self.engine.connect() as conn:
            self.assertEqual(await conn.scalar(text("SELECT count(*) FROM link")), 0)
            self.assertEqual(await conn.scalar(text("SELECT doc_freq FROM token WHERE token='dog'")), 0)
        await self.search.delete("b")
        await self.assert_index({})

    async def test_failed_replacement_rolls_back_every_table(self):
        await self.index.upsert(Document(id="a", text="cat"))
        async with self.engine.begin() as conn:
            await conn.execute(text("ALTER TABLE token_position ADD CHECK (position < 1)"))
        with self.assertRaises(IntegrityError):
            await self.index.upsert(Document(id="a", text="dog dog"))
        await self.assert_index({"a": ["cat"]})
        result, = await self.search.search(query="cat", limit=1)
        self.assertEqual(result.text, "cat")
        async with self.engine.connect() as conn:
            self.assertEqual(await conn.scalar(text("SELECT count(*) FROM token")), 1)

    async def test_retries_whole_transaction_after_deadlock(self):
        # Sequence advances survive rollback. Fail only the first position insert.
        async with self.engine.begin() as conn:
            await conn.execute(text("CREATE SEQUENCE attempts"))
            await conn.execute(text("""
                CREATE FUNCTION fail_once() RETURNS trigger LANGUAGE plpgsql AS $$
                BEGIN
                    IF nextval('attempts') = 1 THEN
                        RAISE EXCEPTION 'simulated deadlock' USING ERRCODE = '40P01';
                    END IF;
                    RETURN NEW;
                END $$
            """))
            await conn.execute(text("""
                CREATE TRIGGER fail_once BEFORE INSERT ON token_position
                FOR EACH ROW EXECUTE FUNCTION fail_once()
            """))
        await self.index.upsert(Document(id="a", text="cat"))
        await self.assert_index({"a": ["cat"]})

    async def test_failed_delete_restores_frequencies(self):
        await self.index.upsert(Document(id="a", text="cat"))
        async with self.engine.begin() as conn:
            await conn.execute(text("CREATE TABLE reference_doc (id text REFERENCES document(id))"))
            await conn.execute(text("INSERT INTO reference_doc VALUES ('a')"))
        with self.assertRaises(IntegrityError):
            await self.index.delete("a")
        await self.assert_index({"a": ["cat"]})

    async def test_concurrent_writers_share_tokens(self):
        keys = [str(i) for i in range(10)]
        await asyncio.gather(*(self.index.upsert(Document(id=k, text="cat dog")) for k in keys))
        await self.assert_index({k: ["cat", "dog"] for k in keys})
        await asyncio.gather(*(
            self.index.delete(k) if int(k) % 2 else
            self.index.upsert(Document(id=k, text="dog fox fox")) for k in keys
        ))
        await self.assert_index({k: ["dog", "fox", "fox"] for k in keys[::2]})

    async def test_concurrent_replacements_and_delete_of_same_document(self):
        bodies = ["red red", "blue green", "green", "red blue red"]
        await self.index.upsert(Document(id="a", text="old"))
        await asyncio.gather(
            *(self.index.upsert(Document(id="a", text=body)) for body in bodies),
            self.index.delete("a"),
        )
        async with self.engine.connect() as conn:
            body = await conn.scalar(text("SELECT full_text FROM document WHERE id='a'"))
        self.assertIn(body, [None, *bodies])
        await self.assert_index({} if body is None else {"a": body.split()})


class HybridIngestionTests(DatabaseTestCase):
    async def test_rejects_lexical_replacement_but_allows_delete(self):
        async with self.engine.begin() as conn:
            await conn.execute(
                text("""
                    INSERT INTO document (id, full_text, len, embedding)
                    VALUES ('a', 'old', 1, :embedding)
                """),
                {"embedding": [1.0] + [0.0] * (EMBED_DIM - 1)},
            )
        with self.assertRaisesRegex(ValueError, "lexical-only"):
            await self.index.upsert(Document(id="a", text="new"))
        async with self.engine.connect() as conn:
            self.assertEqual(await conn.scalar(text("SELECT full_text FROM document")), "old")
        await self.index.delete("a")
        async with self.engine.connect() as conn:
            self.assertEqual(await conn.scalar(text("SELECT count(*) FROM document")), 0)
