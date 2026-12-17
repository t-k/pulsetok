# Releasing `pulsetok` (PyPI Trusted Publisher + GitHub Releases)

This document defines the release configuration and step-by-step release sequence for `pulsetok`.

## 1. One-Time Setup Before First Release

1. **Create the GitHub Repository, Tag Ruleset, and `pypi` Environment**:
   - Create the GitHub repository and configure a repository **Tag Ruleset** (**Settings → Rules → Rulesets → New tag ruleset**) protecting `refs/tags/v*` (restricting tag creation, updates, and deletion to maintainers, and enabling **Require signed commits** so only signed commits can be tagged). *(Note: GitHub's ruleset verifies commit signatures on the tagged commit; use `git tag -s` locally so the annotated tag object itself also carries your maintainer GPG signature on GitHub.)*
   - Add a deployment environment named **`pypi`** under **Settings → Environments → New environment**, set **Deployment branches and tags** to **Selected branches and tags** allowing only tag pattern `v*` (plus required reviewers if desired).
2. **Register Pending Trusted Publisher on PyPI (No API Tokens Needed)**:
   - Open <https://pypi.org/manage/account/publishing/> and add a **Pending Publisher** with the exact values matching `.github/workflows/release.yml`:
     - **PyPI Project Name**: `pulsetok`
     - **Owner**: `<your-github-owner>`
     - **Repository name**: `pulsetok`
     - **Workflow name**: `release.yml`
     - **Environment name**: `pypi`

## 2. Release Checklist & Mandatory Two-Phase Push Order

> **CRITICAL RULE**: Never push `main` and a `vX.Y.Z` release tag at the same time. Always push `main` first, watch every CI job turn green, and only then create and push the signed `vX.Y.Z` tag.

1. **Update Version & Changelog**:
   - Ensure the target version `X.Y.Z` matches across `pyproject.toml`, `python/pulsetok/__init__.py` (`__version__`), and `CMakeLists.txt`, and that `CHANGELOG.md` has a non-empty `## [X.Y.Z] - YYYY-MM-DD` section:
     ```sh
     python3 tools/check_release_version.py --tag vX.Y.Z
     ```
2. **Run Local Verification Gates**:
   ```sh
   make verify-all
   make verify-pequiv
   sh scripts/verify-superopt.sh --source
   python3 tools/make_amalgamation.py --out-dir build/amalgamation --verify
   gh actions-lock --no-fix
   actionlint
   ```
3. **Phase A — Push `main` and Watch CI to Completion**:
   ```sh
   git push origin main
   gh run list --limit 5 --json databaseId,workflowName,headBranch,status,conclusion
   gh run watch <ci-run-id> --exit-status
   ```
   *(Optional before the very first tag: trigger `gh workflow run release.yml` once via `workflow_dispatch` to dry-run the full multi-OS `cibuildwheel` + C11 native bundle build matrix without publishing.)*
4. **Phase B — Tag `vX.Y.Z` (GPG-Signed) and Watch Release Workflow to Completion**:
   ```sh
   git tag -s vX.Y.Z -m "pulsetok vX.Y.Z"
   git push origin vX.Y.Z
   gh run list --limit 5 --json databaseId,workflowName,headBranch,status,conclusion
   gh run watch <release-run-id> --exit-status
   ```
5. **Post-Publish Verification**:
   - Confirm `https://pypi.org/pypi/pulsetok/X.Y.Z/json` returns HTTP `200` and test `uv run --no-project --with pulsetok==X.Y.Z python -c "import pulsetok; print(pulsetok.__version__)"`.
   - Confirm the GitHub Release `vX.Y.Z` includes:
     - All platform wheels (`manylinux`, `musllinux`, `macosx_arm64`, `macosx_x86_64`, `win_amd64`, `win_arm64` across CPython 3.9–3.14) and `pulsetok-X.Y.Z.tar.gz` (`sdist`)
     - SQLite-style single-file C11 amalgamation archives (`pulsetok-amalgamation-vX.Y.Z.tar.gz` and `.zip`)
     - Prebuilt C11 native library & CLI bundles (`pulsetok-c11-vX.Y.Z-<platform>.{tar.gz,zip}`)
     - `SHA256SUMS.txt` and GitHub build provenance attestations
   - **Recovery Note**: PyPI publications are immutable, so `validate-release-artifacts` verifies every PyPI wheel/`sdist` (including CRC-32/gzip stream integrity and OS-specific binary extensions) and every GitHub native/amalgamation bundle *before* `publish-pypi` runs.
     - If `publish-github-release` encounters a transient GitHub API error after `publish-pypi` has already succeeded, use **Re-run failed jobs** (`gh run rerun <release-run-id> --failed`): `publish-pypi` stays skipped while `publish-github-release` idempotently creates or updates the GitHub Release with `--clobber`.
     - `publish-pypi` intentionally keeps `skip-existing: false` so accidental version/tag reuse fails closed. In the rare event PyPI drops an HTTP upload mid-batch after accepting a subset of wheels, verify the already-published filenames and SHA-256 digests against `https://pypi.org/pypi/pulsetok/X.Y.Z/json` and upload only the remaining verified files (or bump the patch version `X.Y.(Z+1)` if any artifact content changed).
