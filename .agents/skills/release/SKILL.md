---
name: release
description: Release a new version of chronos-forecasting to PyPI and deploy versioned docs. Use when asked to cut, prepare, or publish a release (final or release candidate), choose the next version number, or deploy docs for a release.
---

# Releasing chronos-forecasting

The package version comes from git tags via [hatch-vcs](https://github.com/ofek/hatch-vcs). Nothing
in the repo stores the version, so a release needs no version-bump PRs:

- A build from tag `v3.0.1` is version `3.0.1`.
- A build from 5 commits after `v3.0.1` is `3.0.2.dev5+g<sha>`, which sorts below the next
  release.
- A build from a shallow clone without tags (e.g. CI) is `0.1.dev1+g<sha>`. That's expected.

Publishing a GitHub release creates the tag and triggers `.github/workflows/publish-to-pypi.yml`,
which builds from that tag and uploads to PyPI. Docs are deployed manually with `mike` (see
`docs/README.md`).

Versions follow [PEP 440](https://peps.python.org/pep-0440/): final `X.Y.Z`, release candidate
`X.Y.ZrcN`. Tags are `vX.Y.Z` / `vX.Y.ZrcN`. The tag name *is* the version, so a typo in it ships to
PyPI.

Every step that tags, publishes, or deploys is outward-facing and hard to undo (a PyPI version can
never be re-uploaded). Confirm with the user before each of them.

## 1. Pre-flight

1. Agree on the version to release with the user. Pick the bump from the changes since the last
   tag (`git log --oneline $(git describe --tags --abbrev=0 origin/main)..origin/main`): breaking
   API changes bump major, new features bump minor, fixes only bump patch.
2. Check that CI on `main` is green for the commit you will release:
   `gh run list --branch main --workflow ci.yml --limit 5`. Don't release over a red or
   in-progress run.
3. Check there are no open PRs that were meant to land in this release (ask the user).
4. Check that the dependency ranges in `pyproject.toml` are what you want to ship. In particular,
   no dependency should point at a git URL or a pre-release.
5. If the release adds notable user-facing behavior, land a PR that updates `README.md` first
   (e.g. the minimum version in `pip install "chronos-forecasting>=X.Y"` snippets).

Optional sanity check of the artifacts. Tag a local throwaway clone and build there, so the tag
never reaches `origin`:

```bash
git clone -q https://github.com/amazon-science/chronos-forecasting /tmp/chronos-release-check
cd /tmp/chronos-release-check && git tag vX.Y.Z && uv build
unzip -l dist/chronos_forecasting-X.Y.Z-py3-none-any.whl
```

## 2. Publish the GitHub release

Create a draft release on the commit to release (usually the head of `main`):

```bash
gh release create vX.Y.Z --target <commit-sha> --title vX.Y.Z --generate-notes --draft
```

- `--generate-notes` collects merged PRs since the previous tag. Edit the draft so the top
  summarizes highlights and breaking changes.
- For release candidates, add `--prerelease`. pip skips pre-releases unless they are pinned or
  requested with `--pre`.
- A draft doesn't create the tag yet. Publishing does, on `--target`.

Publish the draft (`gh release edit vX.Y.Z --draft=false`, or in the web UI) once the user
approves it. That creates the tag and triggers the PyPI workflow.

## 3. Verify the PyPI upload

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

## 4. Deploy docs (final releases only)

Docs are versioned per minor release (`X.Y`, e.g. `3.0`). A patch release overwrites the docs of
its minor version. Skip this step for release candidates, or deploy them without the `latest`
alias.

```bash
git fetch --tags && git checkout vX.Y.Z
uv run -p 3.11 --no-project --with-requirements docs/requirements.txt \
  mike deploy --push --update-aliases X.Y latest
git checkout main
```

Check the result at https://amazon-science.github.io/chronos-forecasting/ and the version
selector.
