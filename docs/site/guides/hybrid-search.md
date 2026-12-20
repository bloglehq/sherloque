---
description: Search a populated index with keywords and embeddings, then inspect the matches from each retriever.
---

# Query a hybrid index

Use this guide if you already have a populated index with embeddings. The Python `upsert` method currently supports keyword-only indexes. Adding an API key to the [quickstart](../quickstart.md) won't generate document embeddings.

## Check the index

Inside an async function, use a [database engine](../reference/configuration.md) connected to your existing database. Replace `product_docs` with the schema that holds your index.

```python
from sherloque import PostgresIndex, Sherloque

index = await PostgresIndex.open(engine, "product_docs")
print(index.config.embedding)
```

If this prints `None`, the index supports keyword search only. Otherwise, check the stored model, dimensions, and normalization against the embeddings you loaded.

## Search by keyword and meaning

Set `OPENROUTER_API_KEY` in the application environment before starting Python. The default provider sends the query for embedding and sends the query and candidate content for reranking. Only use a provider approved for that data.

```python
search = await Sherloque.from_settings(schema="product_docs", engine=engine)
hits = await search.search(query="I forgot my login details", limit=5)
for hit in hits:
    print(hit.id, hit.title)
```

To [inspect the two sets of matches](results.md), call `retrieve_raw`. With the default configuration, the first list contains keyword matches and the second contains vector matches.
