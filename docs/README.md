# Documentation

The docs are built with [MkDocs](https://www.mkdocs.org/) (Material theme) and versioned with
[mike](https://github.com/jimporter/mike). Config lives in `mkdocs.yml`; doc dependencies are in
`docs/requirements.txt`.

There is no CI deployment yet; the site is deployed manually for stable releases.

`mkdocstrings` reads the API docs from `src/` without importing `chronos`, so the commands below
don't install the project (or torch). Run them from the repo root.

## Preview locally

```bash
uv run -p 3.11 --no-project --with-requirements docs/requirements.txt mkdocs serve
```

Opens a live-reloading preview at http://127.0.0.1:8000.

## Build only (no deploy)

```bash
uv run -p 3.11 --no-project --with-requirements docs/requirements.txt mkdocs build --strict
```

Outputs the static site to `site/`.

## Deploy manually

`mike` commits the built site to the `gh-pages` branch. Docs are versioned per minor release (`X.Y`,
e.g. `3.0`), so a patch release overwrites its minor version's docs. Check out the release tag first;
this also moves the `latest` alias:

```bash
git checkout vX.Y.Z
uv run -p 3.11 --no-project --with-requirements docs/requirements.txt mike deploy --push --update-aliases X.Y latest
```

See `.agents/skills/release/SKILL.md` for the full release process.

On the first deploy, also make the site root redirect to `latest`:

```bash
uv run -p 3.11 --no-project --with-requirements docs/requirements.txt mike set-default --push latest
```

Then enable GitHub Pages from the `gh-pages` branch in the repo settings.
