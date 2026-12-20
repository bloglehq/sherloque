---
description: Look up Python methods, arguments, and return values for creating indexes, writing documents, and searching.
---

# Python API

Import `Sherloque`, `PostgresIndex`, `IndexConfig`, and `EmbeddingConfig` from `sherloque`. Import `Document` from `sherloque.document`. Await all methods listed below.

## Index lifecycle

| Call | Behavior |
| --- | --- |
| `PostgresIndex.create(engine, schema, config)` | Creates the schema and tables and returns a `PostgresIndex`. Fails if the schema exists. |
| `PostgresIndex.open(engine, schema)` | Returns an existing `PostgresIndex`. Raises `ValueError` for a missing index configuration. |
| `Sherloque.from_settings(schema, settings=None, engine=None, model_provider=None)` | Opens the index and returns a search client using its stored configuration. |

Use an async SQLAlchemy engine and a schema name of 1–63 UTF-8 bytes without null bytes. See [configuration](configuration.md) for defaults.

## Documents

| Field | Type | Behavior |
| --- | --- | --- |
| `text` | `str` | Required. Body used for keyword search. |
| `id` | `str` | Generated if omitted. Reuse this ID to replace the document. |
| `title` | `str` or `None` | Optional display title. |
| `metadata` | `dict` or `None` | Optional JSON fields for filtering. |
| `score` | `float` or `None` | Assigned during retrieval or ranking. Scores can change between steps. |

## Writes

- `await search.upsert(document)` inserts or fully replaces a `Document`. Raises `ValueError` on an embedding-enabled index.
- `await search.delete(document_id)` removes the document if present.

Both return `None`. See [index and update documents](../guides/indexing.md).

## Queries

Pass query arguments by keyword. `query` is a string, `limit` is a positive integer, and `where` is an optional [metadata filter](../guides/metadata-filters.md).

| Method | Return value |
| --- | --- |
| `search.search(query=…, limit=…, where=None)` | Up to `limit` ranked documents, or an empty list for no matches. |
| `search.retrieve_raw(query=…, where=None)` | A list of `RetrievalResult` objects with `documents` and `weight`, in retriever order. Skips zero weights. |
| `search.retrieve(query=…, where=None)` | A merged list of documents before reranking. |
| `search.rank(query=…, documents=…, limit=20)` | A ranked list from the supplied documents, truncated to `limit`. |

See [inspect search results](../guides/results.md) for an example of each intermediate step.
