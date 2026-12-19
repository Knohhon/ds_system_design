.PHONY: setup check s3-up s3-down ingest data infra-up infra-down experiments

CONFIG ?= configs/data.json
export CONFIG VERSION VAL_SIZE SEED

DATA_ARGS = --config "$$CONFIG" $(if $(VERSION),--version "$$VERSION")
SPLIT_ARGS = $(if $(VAL_SIZE),--val-size "$$VAL_SIZE") $(if $(SEED),--seed "$$SEED")

setup:
	uv python install
	uv sync --locked
	uv run --locked pre-commit install

check:
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	uv run --locked mypy src

s3-up:
	test -f .env || cp .env.example .env
	docker compose up -d --wait rustfs
	uv run --locked python -m ds_project.data.init_bucket

s3-down:
	docker compose down

ingest:
	uv run --locked python -m ds_project.data.ingest --config "$$CONFIG"

data:
	uv run --locked python -m ds_project.data.download --config "$$CONFIG"
	uv run --locked python -m ds_project.data.convert --config "$$CONFIG"
	uv run --locked python -m ds_project.data.split $(DATA_ARGS) $(SPLIT_ARGS)
	uv run --locked python -m ds_project.data.stats $(DATA_ARGS)
	uv run --locked python -m ds_project.data.publish $(DATA_ARGS)

infra-up: s3-up
	docker compose build trainer mlflow
	docker compose up -d --wait mlflow

experiments: CONFIG = configs/grid.yaml
experiments:
	uv run --locked python -m ds_project.training.experiments --config "$$CONFIG"

infra-down:
	docker compose down
