---
description: Configure PostgreSQL connections, embedding settings, candidate counts, and OpenRouter models.
---

# Configuration

## Database connection

Set `DB_DIRECT_ASYNC_STR` before starting Python. Use an async SQLAlchemy URL such as `postgresql+asyncpg://user:password@localhost:5432/database`. Keep credentials out of source control.

`Sherloque.from_settings` uses this URL when you omit `engine`. Alternatively, pass your own engine and dispose of it when the application shuts down.

```python
import os
from sqlalchemy.ext.asyncio import create_async_engine

engine = create_async_engine(os.environ["DB_DIRECT_ASYNC_STR"])
```

PostgreSQL must have pgvector available. Index creation needs permission to create schemas and install the `vector` extension if it's missing. A database administrator can install it ahead of time with `CREATE EXTENSION IF NOT EXISTS vector;`.

## Index settings

`IndexConfig()` creates a keyword-only index. For an [existing hybrid index](../guides/hybrid-search.md), `index.config.embedding` holds an `EmbeddingConfig` with the model name (`model`), vector dimensions (`dim`, 1–2000), and whether to normalize vectors (`normalize`).

## Candidate count

`BM25RetrieverConfig` defaults to `top_k=10`, `weight=1.0`, `k1=1.5`, and `b=0.75`. Increasing the final search limit alone won't fetch more candidates. This client requests up to 50 keyword matches from an open `index`.

```python
from sherloque import BM25Retriever, BM25RetrieverConfig, ReciprocalRankFusion, Sherloque

search = Sherloque(
    index=index,
    retrievers=[BM25Retriever(index, BM25RetrieverConfig(top_k=50))],
    fuser=ReciprocalRankFusion(),
    rerankers=[],
)
```

## OpenRouter

The default hybrid client uses `OPENROUTER_API_KEY` and the embedding model saved in the index. `OPENROUTER_RERANK_MODEL` defaults to `cohere/rerank-v3.5`. Pass `model_provider` to `Sherloque.from_settings` to use a different provider. Keyword-only queries need no provider.
