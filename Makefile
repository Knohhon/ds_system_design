.PHONY: setup check

setup:
	uv python install
	uv sync --locked
	uv run --locked pre-commit install

check:
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	uv run --locked mypy src