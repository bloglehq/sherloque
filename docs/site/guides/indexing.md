---
description: Keep search results up to date by adding, replacing, and deleting documents with stable IDs.
---

# Index and update documents

Use the [quickstart](../quickstart.md) script with the schema creation line removed. Place these snippets after the two example writes, inside the `try` block. They use a keyword-only index.

## Add an article

Use a stable ID from your source so you can update the same article later. Include searchable words in `text`. Sherloque stores the title for display and indexes the body.

```python
article = Document(
    id="two-factor",
    title="Two-factor authentication",
    text="Save your recovery codes before replacing your phone.",
    metadata={"section": "accounts", "version": 1},
)
await search.upsert(article)
hits = await search.search(query="phone", limit=5)
print([hit.id for hit in hits])  # ['two-factor']
```

## Replace an article

A second write with the same ID replaces the whole document, including metadata. Copy the original if you want to keep fields unchanged.

```python
updated = article.model_copy(update={
    "text": "Download recovery codes from the security tab.",
    "metadata": {"section": "accounts", "version": 2},
})
await search.upsert(updated)
print(await search.search(query="phone", limit=5))  # []
```

## Delete an article

```python
await search.delete("two-factor")
print(await search.search(query="recovery", limit=5))  # []
```

Deleting a missing ID succeeds. You can safely retry a removal when a page disappears from your source.
