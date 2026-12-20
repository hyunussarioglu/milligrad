# Preparing a release

Use `stdgrad` for the repository, Python import and distribution. Before
the first upload, verify the project links and check the name and ownership
on [PyPI](https://pypi.org/project/stdgrad/) and
[TestPyPI](https://test.pypi.org/project/stdgrad/). An absent listing
does not reserve a name.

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
   public API and dataset attribution. Record the release date in the changelog
   once the release is approved.
2. Merge the reviewed changes and check that CI passed for the selected
   commit. Use a clean checkout of that commit with an empty `dist/` directory.
3. Build and test the exact files you plan to publish. A new build requires
   another round of verification.

## Build and verify

From the checkout root in a fresh Python 3.12 virtual environment, run

```bash
python -m pip install --upgrade pip
python -m pip install ".[test,release,notebook]"
python -m pytest tests/ -q -rs
jupyter nbconvert --to notebook --execute examples/notebook_tutorial.ipynb --output-dir build/tutorial
python -m build
python -m twine check --strict dist/*
python scripts/check_dist.py
```

`python -m build` creates the source archive first and builds the universal
wheel from it. The wheel contains the library and its metadata. The source
archive also includes tests, the tutorial, examples, benchmarks, and the
[Iris](../examples/data/README.md) and [digit](../examples/data/digits.md) data with attribution.

`check_dist.py` checks archive contents and installs each file with
`--no-deps` into a separate temporary environment. It verifies the installed
version and import location, checks dependencies, differentiates a tensor and
runs the Iris example. Building from source requires access to the build
backend. If you used a different output directory, pass it to the script.

The [CI workflow](https://github.com/hyunussarioglu/stdgrad/blob/main/.github/workflows/tests.yml)
also runs the suite on the minimum supported Python and compares results
with CPU PyTorch on Python 3.12. It has read-only repository access and
does not publish packages.

## Publish after approval

1. Verify the version and target commit. Create the matching annotated Git
   tag and draft a GitHub release from the dated changelog entry. Use full
   GitHub links in the release notes. Attach the verified wheel and source
   archive from `dist/`.
2. For a first release, rehearse on [TestPyPI](https://test.pypi.org/) with
   `python -m twine upload --repository testpypi dist/*`. Use credentials for
   that index only. In a separate environment install the exact version with
   `python -m pip install --no-deps --index-url https://test.pypi.org/simple/ "stdgrad==VERSION"`,
   replacing `VERSION` with the candidate version. Verify
   `python -I -c "import stdgrad as sg; print(sg.__version__)"`.
3. Confirm the production project name and version. Upload the same verified
   files with `python -m twine upload --repository pypi dist/*` using PyPI
   credentials. Keep credentials out of commands, repository files and logs.
   PyPI filenames cannot be reused. If a published build needs a fix, prepare
   a new version.
4. Repeat the clean installation against PyPI, verify the project links and
   files, and publish the GitHub release. Start a new unreleased changelog
   section for subsequent changes.
