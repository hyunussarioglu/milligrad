# Preparing a release

The repository, Python import and distribution all use `stdgrad`.
Check existing versions on [PyPI](https://pypi.org/project/stdgrad/)
and [TestPyPI](https://test.pypi.org/project/stdgrad/) before preparing
a new release.

## Version and release notes

Use the literal `__version__` in [stdgrad/__init__.py](../stdgrad/__init__.py)
as the single source for build metadata. Use `MAJOR.MINOR.PATCH` versions
and tag the matching commit `vMAJOR.MINOR.PATCH`.

During 0.x development, increment the patch for compatible fixes and
the minor version for new features or breaking changes. Document migration
steps and checkpoint compatibility in the [changelog](../CHANGELOG.md).
For a stable 1.x series, reserve major increments for breaking changes.
Checkpoint format numbers evolve separately from package versions.

1. Review the unreleased notes, Python minimum, [PyPI description](pypi.md),
   public API and dataset attribution. Once approved, update the installation
   sections in the README and [getting started guide](index.md). Check the
   [API index](api.md) for references to the previous version. Replace
   `unreleased` with the release date in the changelog heading, for example
   `## 0.2.0 (YYYY-MM-DD)`.
   Both public upload targets require a dated entry. Local builds do not.
2. Merge the reviewed changes and check that CI passed for the selected
   commit. Use a clean checkout of that commit with an empty `dist/` directory.
3. Build and test the exact files you plan to publish. A new build requires
   another round of verification.

## Build and verify

For 0.2.0, run the following in a fresh Python 3.12 virtual environment
from the checkout root. Substitute the new version for subsequent releases.

```bash
python -m pip install --upgrade pip
python -m pip install ".[test,release,notebook]"
python -m pytest tests/ -q -rs
jupyter nbconvert --to notebook --execute examples/notebook_tutorial.ipynb --output-dir build/tutorial
python -m build
python -m twine check --strict dist/*
python scripts/check_dist.py --version 0.2.0 --require-dated-notes
(cd dist && sha256sum * > ../SHA256SUMS)
```

`python -m build` creates the source archive first and builds the universal
wheel from it. The wheel contains the library and its metadata. The source
archive also includes tests, the tutorial, examples, benchmarks, and the
[Iris](../examples/data/README.md) and [digit](../examples/data/digits.md) data with attribution.

`check_dist.py` checks archive contents and installs each file with
`--no-deps` into a separate temporary environment. It verifies the installed
version and import location, checks dependencies, differentiates a tensor,
executes the examples from the PyPI description and runs the Iris example.
Omit `--require-dated-notes` when testing an undated development build.
Building from source requires access to the build backend. If you used
a different output directory, pass it to the script.

The [CI workflow](https://github.com/hyunussarioglu/stdgrad/blob/main/.github/workflows/tests.yml)
also runs the suite on the minimum supported Python and compares results
with CPU PyTorch on Python 3.12. It has read-only repository access and
does not publish packages.

## Review a local build

Keep `SHA256SUMS` outside `dist/` so that the directory contains exactly
one wheel and one source archive. Before using a copy, run
`(cd dist && sha256sum -c ../SHA256SUMS)` and compare the results with
the original build. Install the wheel into a fresh virtual environment
and check the version in isolated mode so the checkout cannot mask a
broken install.

```bash
python -m pip install --no-deps ./dist/stdgrad-0.2.0-py3-none-any.whl
python -I -c "import stdgrad as sg; print(sg.__version__)"
```

## Publish after approval

The [Release workflow](https://github.com/hyunussarioglu/stdgrad/actions/workflows/release.yml)
only runs on manual dispatch from `main`. Pushing, merging or tagging a
commit never publishes a package. The workflow checks that the selected
commit passed the Tests workflow and that the version matches both files.
The default **build** target creates a downloadable GitHub Actions artifact
without contacting either upload service.

### One-time setup

Create two GitHub environments, `testpypi` and `pypi`. Restrict deployment
to `main` and set a required reviewer for production where available.
Configure [Trusted Publishing](https://docs.pypi.org/trusted-publishers/)
separately on each index. For a new project, add a pending publisher
under the account's publishing settings. For an existing project, use
its publishing settings after verifying ownership.

| Setting | TestPyPI | PyPI |
| --- | --- | --- |
| Project | `stdgrad` | `stdgrad` |
| Owner | `hyunussarioglu` | `hyunussarioglu` |
| Repository | `stdgrad` | `stdgrad` |
| Workflow filename | `release.yml` | `release.yml` |
| Environment | `testpypi` | `pypi` |

Only the publishing job can request an identity token. It downloads
the checked files without checking out or building the source. No PyPI
API token is needed.

### Rehearse and promote

1. After approval, select **Actions → Release → Run workflow** on `main`.
   Enter the version without the `v` prefix and choose **testpypi**. This
   creates a new build from the selected commit and publishes it publicly
   on TestPyPI. The job summary records both SHA-256 digests.
2. Wait for verification. It compares the index metadata and downloads
   with the two checked files, then tests each install. Save the successful
   run ID from the URL and download its `testpypi-files` artifact. Keep
   those files for the GitHub release. If an index is slow to update,
   rerun just the failed verification job after checking the listing.
3. After production approval, run **Release** again on the same commit.
   Choose **pypi**, supply the same version and enter the TestPyPI run ID.
   The workflow uses the rehearsal files, rechecks them against TestPyPI
   and uploads those exact bytes to PyPI. A changed commit or missing
   artifact stops promotion. PyPI filenames cannot be reused.
4. Once the production verification passes, create the annotated tag
   `vMAJOR.MINOR.PATCH` at that commit. Draft the GitHub release from the
   dated changelog entry with absolute links. Attach the two verified files,
   check their hashes against the summary, then publish the GitHub release.
   Start a new unreleased changelog section.

To repeat the comparison locally, put the two rehearsal files in an empty
`dist/` directory at the selected commit. Run
`python scripts/check_dist.py --version 0.2.0 --index testpypi` or use
`--index pypi` for production. Both commands only read from the index.
