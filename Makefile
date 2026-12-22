.DEFAULT_GOAL := help

.PHONY: help install install-dev test lint typecheck format run demo dev build-image run-image e2e e2e-docker notebook clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install production dependencies, server included
	uv sync --no-dev --extra server

install-dev: ## Install all dependencies including dev
	uv sync

hooks: ## Install pre-commit hooks into the local git repo
	uv run pre-commit install --hook-type pre-commit --hook-type commit-msg

test: ## Run test suite with coverage
	uv run pytest -n 4

test-watch: ## Run tests in watch mode (requires pytest-watch)
	uv run ptw

lint: ## Lint with ruff
	uv run ruff check src tests examples

format: ## Format with ruff
	uv run ruff format src tests examples

typecheck: ## Run mypy
	uv run mypy src

check: lint typecheck test ## Run all checks

run: ## Run the A2A server with the settings in .env
	uv run serve

demo: ## Run the A2A server on the bundled synthetic traces
	TRACES_PATH=examples/synthetic/traces.jsonl FAMILIES_PATH=examples/synthetic/families.yaml uv run serve

dev: ## Run with the settings in .env and auto-reload
	uv run uvicorn bayesian_control_tower.server:create_app --factory --reload --port 8000

build-image: ## Build the Docker image
	docker build -t bayesian-control-tower:local .

DATA ?= examples/synthetic
run-image: ## Run the image on DATA, a folder with traces.jsonl and families.yaml
	docker run --rm -p 8000:8000 $(if $(wildcard .env),--env-file .env) \
		-e PORT=8000 -e TRACES_PATH=/data/traces.jsonl -e FAMILIES_PATH=/data/families.yaml \
		-v "$(abspath $(DATA)):/data:ro" bayesian-control-tower:local

e2e: ## End-to-end tests against a local server process
	uv run pytest --no-cov tests/test_e2e.py

e2e-docker: ## Build the image and run the end-to-end tests against it
	./scripts/e2e_docker.sh

notebook: ## Open the tutorial
	uv run jupyter lab notebooks/01_tutorial.ipynb

clean: ## Remove build artifacts and caches
	rm -rf .venv dist .mypy_cache .ruff_cache .pytest_cache __pycache__
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
