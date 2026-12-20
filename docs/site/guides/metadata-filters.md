---
description: Narrow search results by section, version, or other metadata. Combine conditions and filter by numeric ranges.
---

# Filter by metadata

Pass `where` to `search` to restrict matches. Run these examples inside the [quickstart](../quickstart.md) after indexing both articles.

## Match a field

```python
hits = await search.search(query="password", limit=5, where={"section": "accounts"})
print([hit.id for hit in hits])  # ['reset']
```

Change `accounts` to `billing` and the same query returns an empty list. A filter narrows the text matches.

## Combine conditions

Each dictionary has one key. Use `$and` to require every condition or `$or` to accept any. Both need at least two conditions and can nest.

```python
hits = await search.search(
    query="password",
    limit=5,
    where={"$and": [
        {"section": "accounts"},
        {"version": {"$gte": 2}},
    ]},
)
print([hit.id for hit in hits])  # ['reset']
```

## Supported operators

| Operator | Value | Example |
| --- | --- | --- |
| `$eq` or direct value | String, number, or boolean | `{"section": {"$eq": "accounts"}}` |
| `$gt`, `$gte`, `$lt`, `$lte` | Number | `{"version": {"$lt": 3}}` |
| `$and`, `$or` | List of filters | `{"$or": [{"version": 1}, {"version": 2}]}` |

Store version numbers as numbers for range filters. An invalid expression raises `InvalidMetadataFilterError` from `sherloque.metadata_filtering`.
