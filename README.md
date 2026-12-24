# thermpy
Thermal image processing tooling - radiance to temperature conversion.

## Installation

```bash
pip install thermpy
```

## Some history
This repository has been unearthed from an earlier, archived repository hosted on **Google Code** back in 2011. Google Code has since been shut down. Over the course of time, Python and the scientific Python ecosystem has evolved quite a bit. The syntax, libraries of this project relied on Python 2, which has since been entirely discontinued. Hence, this project has been rewritten to work with modern tools.

## What it does
In thermal remote sensing, sensors such as infrared cameras don't capture temperature directly. Rather, they record radiance - or radiant temperature. This project helps convert radiant temperature to kinetic temperature - the physical temperature we feel when we touch and use in all practical cases. This project uses numerical methods and develops algorithms to perform Plank's law calculations.

You can use this library `thermpy` to convert a list of radiance values to temperatures. You can also provide it a path to an image file and convert the entire image from radiance values to temperatures.

When converting radiance to kinetic temperature, a property of the material under study called "emissivity" comes into play. You can use
the `emissivity` module of the `thermpy` library to compute that.

## Development commands

Run `make help` to list the available commands. 

- Use `make lint` for Ruff, type checks,
- Use `make test` for pytest.
- Use `make check_all` runs all pre-commit hooks
- Use `make format` applies Ruff fixes and formatting.
- Use `make build_dist` to build and validate the wheel and source distribution.

## Releasing

Packages are published by [`.github/workflows/publish.yml`](.github/workflows/publish.yml)
using PyPI Trusted Publishing, so no API tokens are stored anywhere.

| Trigger | Publishes to | Version uploaded |
| --- | --- | --- |
| Actions → *Publish package* → **Run workflow** | TestPyPI | `X.Y.Z.devN` |
| GitHub Release marked **pre-release** | TestPyPI | `X.Y.Z.devN` |
| GitHub Release (full) tagged `vX.Y.Z` | PyPI | `X.Y.Z` (must match `pyproject.toml`) |

`N` is the workflow run number, so trial runs never collide. Every run executes the
test suite first.

The version lives only in `pyproject.toml` (and its mirror in `uv.lock`). Don't edit
it by hand. To cut a real release:

1. On an up-to-date `main` with a clean working tree, run `make check_all`, `make test`
   and `make build_dist`.
2. Run `make bump_patch` (bug fixes), `make bump_minor` (new features) or
   `make bump_major` (breaking changes). This updates both files and commits the change.
3. Push the commit: `git push`.
4. Run `make release`. It creates a **draft** GitHub Release tagged `v<version>`,
   with release notes generated from the commits since the last release.
5. Review the draft on GitHub and click **Publish release**. That starts the upload to PyPI.

`make release` refuses to run if the working tree is dirty, if `main` is not pushed,
or if the tag already exists. The workflow then checks again that the tag matches the
package version before it uploads anything.

PyPI versions are immutable: a version can be uploaded only once, even if it is later
deleted, so each release needs a new version.

## Running the notebooks
You can run the marimo notebooks (similar to Jupyter notebooks) to see examples and test the library.

```bash
uv run --group docs marimo edit notebooks/
```

### Building notebooks to static HTML
Running the export will execute the notebooks and save them as HTML. We store the output in `_site`, which get uploaded to GH pages via GH actions.

```bash
make build_docs
```

Use `make build_docs DOCS_DIR=path/to/output` to choose another output directory.
