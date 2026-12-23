.DEFAULT_GOAL := help

DOCS_DIR ?= _site

.PHONY: help lint format typecheck test check check_all build_docs build_dist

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
