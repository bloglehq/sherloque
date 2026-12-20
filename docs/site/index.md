---
description: Add search to a Python app with PostgreSQL and pgvector. Start with a working example, then explore the guides and API reference.
---

# Sherloque for Python

Sherloque adds search to a Python application. Store English text and metadata in PostgreSQL, then return matching documents by keyword or filter them by fields such as product, version, or team.

**[Run your first search](quickstart.md)** to build a searchable help center with two articles. You'll need Python 3.12+, PostgreSQL with pgvector, and no model API key.

## Search an existing index

If you've already created the `help_center` index, run this inside an async function with a [configured database connection](reference/configuration.md).

```python
from sherloque import Sherloque

search = await Sherloque.from_settings(schema="help_center")
hits = await search.search(query="password", limit=5, where={"section": "accounts"})
for hit in hits:
    print(hit.id, hit.title)
```

## Common tasks

| I want to… | Guide |
| --- | --- |
| Keep search in sync when an article changes | [Index, replace, and delete documents](guides/indexing.md) |
| Show only articles for a given version | [Filter by metadata](guides/metadata-filters.md) |
| Find out why a result is missing | [Inspect search results](guides/results.md) |
| Search an existing index with embeddings | [Query a hybrid index](guides/hybrid-search.md) |

See the [Python API](reference/api.md) for method signatures and return values.
