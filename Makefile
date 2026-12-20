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

.PHONY: export serve-up verify load-test serve-down
SERVING_CONFIG ?= ./configs/serving.yaml
export SERVING_CONFIG
SERVING_ARGS = --config "$$SERVING_CONFIG"

export:
	uv run --locked --index https://download.pytorch.org/whl/cpu \
		--with 'torch==2.8.0+cpu; sys_platform == "linux"' \
		--with 'torch==2.8.0; sys_platform == "darwin"' \
		--with onnx==1.19.0 --with onnxruntime==1.22.0 \
		python -m ds_project.serving.export $(SERVING_ARGS)

serve-up:
	uv run --locked python -m ds_project.serving.config $(SERVING_ARGS)
	docker compose up --build -d --wait triton serving

verify:
	uv run --locked python -m ds_project.serving.verify $(SERVING_ARGS)

load-test:
	uv run --locked python -m ds_project.serving.load_test $(SERVING_ARGS)

serve-down:
	docker compose stop serving triton

.PHONY: demo-up demo-down

demo/uv.lock: demo/pyproject.toml
	uv lock --project demo

demo-up: demo/uv.lock
	uv run --locked python -m ds_project.serving.config $(SERVING_ARGS)
	docker compose up --build -d --wait triton serving demo

demo-down:
	docker compose stop demo serving triton
