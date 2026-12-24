.DEFAULT_GOAL := help

DOCS_DIR ?= _site

.PHONY: help lint format typecheck test check check_all build_docs build_dist \
	bump_patch bump_minor bump_major release

help:
	@printf '%s\n' \
		'Available targets:' \
		'  make lint        Check Python lint and formatting (without fixing)' \
		'  make format      Apply Ruff lint fixes and formatting' \
		'  make typecheck   Run Pyright on src/' \
		'  make test        Run the pytest suite' \
		'  make check_all   Run all pre-commit hooks (may modify files)' \
		'  make build_dist  Build and validate wheel and source distributions' \
		'  make build_docs  Export notebooks to _site/ (override with DOCS_DIR=...)' \
		'  make bump_patch  Bump version (0.1.0 -> 0.1.1) and commit; also bump_minor, bump_major' \
		'  make release     Create a draft GitHub Release tagged v<current version>' \
		'  make help        Show this help'

lint:
	uv run ruff check src tests notebooks
	uv run ruff format --check --line-length=100 src tests notebooks
	uv run pyright src

format:
	uv run ruff check --fix src tests notebooks
	uv run ruff format --line-length=100 src tests notebooks

test:
	uv run pytest

check_all:
	uv run pre-commit run --all-files

build_docs:
	uv run --frozen --group docs python scripts/build_site.py "$(DOCS_DIR)"

build_dist:
	uv build --out-dir dist
	uvx --from twine twine check --strict dist/*

# --- Versioning and releases -------------------------------------------------
# pyproject.toml is the single source of truth for the version. `uv version --bump`
# rewrites it together with the matching entry in uv.lock.

define require_clean_tree
	@test -z "$$(git status --porcelain)" || \
		{ echo "error: commit or stash your changes first" >&2; exit 1; }
endef

bump_patch bump_minor bump_major:
	$(require_clean_tree)
	uv version --bump $(@:bump_%=%)
	git commit -am "Bump version to $$(uv version --short)"
	@echo "Next: push this commit to main (or merge its PR), then run: make release"

release:
	$(require_clean_tree)
	git fetch --quiet origin main
	@test "$$(git rev-parse HEAD)" = "$$(git rev-parse origin/main)" || \
		{ echo "error: HEAD must match origin/main (check out main, then pull or push)" >&2; exit 1; }
	@tag="v$$(uv version --short)"; \
	if git ls-remote --exit-code --tags origin "refs/tags/$$tag" >/dev/null; then \
		echo "error: $$tag already exists; bump the version first (make bump_patch)" >&2; exit 1; \
	fi; \
	gh release create "$$tag" --draft --target "$$(git rev-parse HEAD)" --title "$$tag" --generate-notes
	@echo "Review the draft on GitHub and click Publish: that triggers the PyPI upload."
