---
name: release
description: Release a new version of chronos-forecasting to PyPI and deploy versioned docs. Use when asked to cut, prepare, or publish a release (final or release candidate), bump the package version, or deploy docs for a release.
---

# Releasing chronos-forecasting

The version lives in `src/chronos/__about__.py` (read by hatchling). Publishing a GitHub release
triggers `.github/workflows/publish-to-pypi.yml`, which builds from the release tag and uploads to
PyPI. Docs are deployed manually with `mike` (see `docs/README.md`).

Between releases, `main` carries a `.dev0` version (e.g. `3.0.1.dev0`), so a source install of
`main` sorts below the next release and is never mistaken for one.

Versions follow [PEP 440](https://peps.python.org/pep-0440/): final `X.Y.Z`, release candidate
`X.Y.ZrcN`, development `X.Y.Z.dev0`. Tags are `vX.Y.Z` / `vX.Y.ZrcN`.

Every step that pushes, tags, publishes, or deploys is outward-facing and hard to undo (a PyPI
version can never be re-uploaded). Confirm with the user before each of them.

## 1. Pre-flight

1. Agree on the version to release with the user. Pick the bump from the changes since the last
   tag (`git log --oneline $(git describe --tags --abbrev=0)..origin/main`): breaking API changes
   bump major, new features bump minor, fixes only bump patch.
2. Check that CI on `main` is green for the commit you will release:
   `gh run list --branch main --workflow ci.yml --limit 5`. Don't release over a red or
   in-progress run.
3. Check there are no open PRs that were meant to land in this release (ask the user).
4. Check that the dependency ranges in `pyproject.toml` are what you want to ship. In particular,
   no dependency should point at a git URL or a pre-release.

## 2. Set the release version

Open a PR against `main` that changes `src/chronos/__about__.py` from the `.dev0` version to the
release version, e.g. `3.0.1.dev0` → `3.0.1` (or `3.1.0` if the bump is larger than planned).
Title it `Bump version to X.Y.Z`. Merge it after CI passes.

If the release adds notable user-facing behavior, update `README.md` in the same PR (e.g. the
minimum version in `pip install "chronos-forecasting>=X.Y"` snippets).

Optional sanity check of the built artifacts from the merged commit:

```bash
uv build && unzip -l dist/chronos_forecasting-X.Y.Z-py3-none-any.whl
```

## 3. Publish the GitHub release

On the merge commit of the version bump PR:

```bash
gh release create vX.Y.Z --target <merge-commit-sha> --title vX.Y.Z --generate-notes --draft
```

- `--generate-notes` collects merged PRs since the previous tag. Edit the draft so the top
  summarizes highlights and breaking changes.
- For release candidates, add `--prerelease`. pip skips pre-releases unless they are pinned or
  requested with `--pre`.
- The tag must match `__about__.py` with a `v` prefix. Double-check before publishing.

Publish the draft (`gh release edit vX.Y.Z --draft=false`, or in the web UI) once the user
approves it. That triggers the PyPI workflow.

## 4. Verify the PyPI upload

1. Watch the workflow: `gh run list --workflow publish-to-pypi.yml --limit 1`, then
   `gh run watch <id>`. The `release` environment may need an approval in the GitHub UI.
2. Once it succeeds, install it in a clean environment:

   ```bash
   uv run --no-project --isolated -p 3.11 --with "chronos-forecasting==X.Y.Z" \
     python -c "import chronos; print(chronos.__version__)"
   ```

If the upload fails after the tag exists, fix the problem and re-run the workflow. Don't move the
tag after a successful upload. If a broken version reached PyPI, yank it on PyPI and release
`X.Y.Z+1`, since the same version number cannot be uploaded twice.

## 5. Deploy docs (final releases only)

Docs are versioned per minor release (`X.Y`, e.g. `3.0`). A patch release overwrites the docs of
its minor version. Skip this step for release candidates, or deploy them without the `latest`
alias.

```bash
git checkout vX.Y.Z
uv run -p 3.11 --no-project --with-requirements docs/requirements.txt \
  mike deploy --push --update-aliases X.Y latest
git checkout main
```

Check the result at https://amazon-science.github.io/chronos-forecasting/ and the version
selector.

## 6. Start the next development cycle

Open a PR against `main` that sets `src/chronos/__about__.py` to the next patch version with a
`.dev0` suffix, e.g. `3.0.1` → `3.0.2.dev0`, titled `Bump version post X.Y.Z`. Use the next patch
even if the next release will likely be a minor or major: `3.0.2.dev0` sorts below any later
release, and step 2 sets the real number.

After a release candidate (`X.Y.ZrcN`), skip this step: the next version is either `X.Y.Zrc(N+1)`
or `X.Y.Z`, both of which sort above `X.Y.ZrcN`.
