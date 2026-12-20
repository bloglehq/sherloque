# Sherloque

Sherloque is a Python search engine for English documents backed by PostgreSQL and pgvector.

[Documentation](https://docs.sherloque.xyz/) · [Quickstart](https://docs.sherloque.xyz/quickstart/) · [Python API](https://docs.sherloque.xyz/reference/api/)

## Work on the docs

Edit pages in `docs/site/` and update the navigation in `zensical.toml`. The quickstart includes `examples/quickstart.py` directly.

```sh
uv run --locked --only-group docs zensical serve
uv run --locked --only-group docs zensical build --strict --clean
```

Cloudflare Workers Builds publishes changes on `main` to [docs.sherloque.xyz](https://docs.sherloque.xyz/). It watches `docs/site/*`, `examples/quickstart.py`, `zensical.toml`, `pyproject.toml`, `uv.lock`, and `wrangler.docs.jsonc`.

For a manual deployment after a clean build, maintainers with Cloudflare access can publish the generated `site/` directory to `docs.sherloque.xyz` with `npx wrangler@4 deploy --config wrangler.docs.jsonc`.
