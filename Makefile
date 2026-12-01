# Shortcuts.  `make help` lists them.

PYTHON ?= python3
VENV   ?= .venv
PIP    := $(VENV)/bin/python -m pip
BIN    := $(VENV)/bin

.DEFAULT_GOAL := help
.PHONY: help install install-dev venv test lint format check build windows-kit docker docker-up docker-down doctor serve clean

help:  ## this list
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "} {printf "  %-12s %s\n", $$1, $$2}'

venv:
	@test -d $(VENV) || $(PYTHON) -m venv $(VENV)

install: venv  ## install the backend into ./.venv (add MODELS=1 for the detection stack)
	$(PIP) install --upgrade pip
	$(PIP) install ".$(if $(MODELS),[models])"

install-dev: venv  ## an editable install with the test and lint tools
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"

test:  ## run the tests
	$(BIN)/python -m pytest -q

lint:  ## ruff: lint and formatting
	$(BIN)/ruff check src tests
	$(BIN)/ruff format --check src tests

format:  ## ruff: fix what can be fixed, format
	$(BIN)/ruff check --fix src tests
	$(BIN)/ruff format src tests

check: lint test  ## lint and test

build:  ## build the wheel and the source archive into ./dist
	$(PIP) install --quiet build
	$(BIN)/python -m build

windows-kit:  ## the Windows installer's build kit: dist/Sportstrack-<version>-windows-installer-kit.zip
	$(PYTHON) packaging/windows/make_kit.py

docker:  ## build the container image (CPU PyTorch, models included)
	docker compose build

docker-up:  ## start the backend in Docker
	docker compose up -d

docker-down:  ## stop it (a running session is finished first)
	docker compose down

doctor:  ## is this machine ready to run the backend?
	$(BIN)/sportstrack doctor

serve:  ## run the backend in the foreground (SPORTSTRACK_* settings)
	$(BIN)/sportstrack serve

clean:  ## remove build files and caches
	rm -rf build dist src/*.egg-info .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
