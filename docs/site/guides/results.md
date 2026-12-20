---
description: Trace a missing document from keyword matches through merging and reranking to the final results.
---

# Inspect search results

If a document is missing, compare the matches at each step. Run the following inside the [quickstart](../quickstart.md) after the writes.

## Check the matches

```python
query = "password"
groups = await search.retrieve_raw(query=query)
for group in groups:
    print(group.weight, [doc.id for doc in group.documents])
# 1.0 ['reset']
```

Each enabled retriever returns its own list. On the quickstart index there's one list from BM25. If the ID is missing, check the document body, try the query without a metadata filter, and check the [candidate count](../reference/configuration.md#candidate-count).

## Compare the final order

```python
candidates = await search.retrieve(query=query)
print([doc.id for doc in candidates])  # ['reset']
results = await search.rank(query=query, documents=candidates, limit=5)
print([doc.id for doc in results])  # ['reset']
```

`retrieve` merges the lists and removes duplicate IDs. `rank` runs any configured rerankers and applies the limit. If an article disappears here, increase `limit` and compare positions. For normal requests, `search` runs both steps for you.
