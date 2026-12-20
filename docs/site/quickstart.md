---
description: Index two help articles and run your first keyword search with Python and PostgreSQL. No model API key required.
---

# Run your first search

Index two help articles and find one by keyword. This example runs locally with Python 3.12+, [uv](https://docs.astral.sh/uv/getting-started/installation/), Git, and Docker. It uses BM25 keyword search and needs no API key.

## 1. Install the project

```bash
git clone https://github.com/bloglehq/sherloque.git
cd sherloque
uv sync --python 3.12
uv run python -m nltk.downloader punkt_tab wordnet
```

The last command downloads the English text resources used during indexing and search.

## 2. Start PostgreSQL

```bash
docker run -d --name sherloque-demo \
  -e POSTGRES_USER=sherloque -e POSTGRES_PASSWORD=sherloque \
  -e POSTGRES_DB=sherloque -p 127.0.0.1:5433:5432 pgvector/pgvector:pg17
docker exec sherloque-demo pg_isready -U sherloque -d sherloque
```

Wait until `pg_isready` reports `accepting connections`. Set the connection URL in this terminal.

```bash
export DB_DIRECT_ASYNC_STR='postgresql+asyncpg://sherloque:sherloque@127.0.0.1:5433/sherloque'
```

Already have a database? Use its [connection URL](reference/configuration.md) and an unused schema name. Sherloque requires pgvector even for keyword search.

## 3. Index and search

Save this as `quickstart.py` in the repository root, or run the [included example](https://github.com/bloglehq/sherloque/blob/main/examples/quickstart.py) with `uv run python examples/quickstart.py`. Run it only once before removing the schema creation line.

```python
--8<-- "examples/quickstart.py"
```

```bash
uv run python quickstart.py
```

You should see one match.

```text
reset Reset your password
```

## 4. Run another query

Remove the `await PostgresIndex.create(...)` line after the first run. The index persists in PostgreSQL, and creating the same schema twice fails. Change the query to `"invoice"` and rerun the script. You should see `invoice Download an invoice`.

Next, [update an article](guides/indexing.md) or [restrict results to one section](guides/metadata-filters.md). Keep the database running for these guides.

When you're done, `docker rm -fv sherloque-demo` removes the demo container and its anonymous volumes.
