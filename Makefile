PYTHON ?= .venv/bin/python
CARGO ?= cargo
KAGGLE ?= .venv/bin/kaggle
CARGO_ENV := PATH="$$HOME/.cargo/bin:$$PATH"
export PYTHONPATH := python

.PHONY: help setup train train-real download-data dev build test test-python test-rust clean

help:
	@printf '%s\n' \
	  'Aegis fraud risk scoring' \
	  '' \
	  '  make setup          Create .venv and install Python packages' \
	  '  make download-data  Download and unzip IEEE-CIS CSVs into data/ieee_cis (needs Kaggle CLI)' \
	  '  make train          Train the MLP (uses data/ieee_cis when present, else synthetic data)' \
	  '  make train-real     Train on Kaggle IEEE-CIS data in data/ieee_cis (chronological split)' \
	  '  make dev            Run the Aegis API and dashboard on port 3000 (needs DATABASE_URL)' \
	  '  make build          Build the release Rust binary (rust/target/release/aegis-api)' \
	  '  make test           Run the Python and Rust tests (Rust tests need TEST_DATABASE_URL)' \
	  '  make test-python    Run only the Python tests (no database needed)' \
	  '  make clean          Remove build output and caches'

setup:
	python3 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

download-data:
	@set -e; \
	if [ -z "$$KAGGLE_API_TOKEN" ] && [ -n "$$Kaggle_token" ]; then \
	  export KAGGLE_API_TOKEN="$$Kaggle_token"; \
	fi; \
	if [ "$$FORCE" != "1" ] && [ -s data/ieee_cis/train_transaction.csv ] && [ -s data/ieee_cis/train_identity.csv ]; then \
	  echo "IEEE-CIS CSVs already present in data/ieee_cis/; skipping download"; \
	  exit 0; \
	fi; \
	if [ -z "$$KAGGLE_API_TOKEN" ] && [ -z "$$KAGGLE_KEY" ] && [ ! -f "$$HOME/.kaggle/access_token" ] && [ ! -f "$$HOME/.kaggle/kaggle.json" ]; then \
	  echo "Kaggle credentials not found. Save KAGGLE_API_TOKEN in project secrets, or put an API token in ~/.kaggle/access_token."; \
	  exit 1; \
	fi; \
	mkdir -p data/ieee_cis; \
	WROTE_TOKEN=0; \
	cleanup() { if [ "$$WROTE_TOKEN" = "1" ]; then rm -f "$$HOME/.kaggle/access_token"; fi; }; \
	trap cleanup EXIT; \
	if [ -n "$$KAGGLE_API_TOKEN" ] && [ ! -f "$$HOME/.kaggle/kaggle.json" ] && [ ! -f "$$HOME/.kaggle/access_token" ]; then \
	  ver=$$($(KAGGLE) --version 2>/dev/null | sed -n 's/.* \([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1 \2/p' | tail -n 1); \
	  maj=$${ver%% *}; min=$${ver##* }; \
	  if [ -n "$$maj" ] && { [ "$$maj" -gt 1 ] || { [ "$$maj" -eq 1 ] && [ -n "$$min" ] && [ "$$min" -ge 8 ]; }; }; then \
	    echo "Using KAGGLE_API_TOKEN from the environment."; \
	  else \
	    mkdir -p "$$HOME/.kaggle"; chmod 700 "$$HOME/.kaggle"; \
	    printf '%s' "$$KAGGLE_API_TOKEN" > "$$HOME/.kaggle/access_token"; chmod 600 "$$HOME/.kaggle/access_token"; \
	    WROTE_TOKEN=1; \
	    echo "Wrote temporary ~/.kaggle/access_token for this download."; \
	  fi; \
	fi; \
	$(KAGGLE) competitions download -c ieee-fraud-detection -p data/ieee_cis; \
	if [ -f data/ieee_cis/ieee-fraud-detection.zip ]; then \
	  unzip -o data/ieee_cis/ieee-fraud-detection.zip -d data/ieee_cis; \
	fi

train:
	$(PYTHON) -m fraudlab.train --dataset auto --data-dir data/ieee_cis --rows 20000 --fraud-rate 0.04 --seed 42 --output models/fraud_model.json --dataset-out data/transactions.csv

train-real:
	$(PYTHON) -m fraudlab.train --dataset ieee-cis --data-dir data/ieee_cis --output models/fraud_model.json

dev:
	@if [ -z "$$DATABASE_URL" ]; then \
	  echo "DATABASE_URL is not set. Export the Postgres connection URL (for example from Neon) before make dev."; \
	  exit 1; \
	fi
	cd rust && PORT=$${PORT:-3000} DATABASE_URL="$$DATABASE_URL" $(CARGO_ENV) $(CARGO) run --release

build:
	cd rust && $(CARGO_ENV) $(CARGO) build --release

test-python:
	$(PYTHON) -m pytest python/tests -q

test-rust:
	@if [ -z "$$TEST_DATABASE_URL" ]; then \
	  echo "TEST_DATABASE_URL is not set. Point it at a separate test database or Neon branch (do not use DATABASE_URL)."; \
	  exit 1; \
	fi
	@if [ "$$TEST_DATABASE_URL" = "$$DATABASE_URL" ] || [ "$$TEST_DATABASE_URL" = "$$DATABASE_URL_UNPOOLED" ]; then \
	  echo "TEST_DATABASE_URL must not equal DATABASE_URL. Use a separate test database or Neon branch."; \
	  exit 1; \
	fi
	cd rust && TEST_DATABASE_URL="$$TEST_DATABASE_URL" $(CARGO_ENV) $(CARGO) test

test: test-python test-rust

clean:
	rm -rf rust/target .pytest_cache python/fraudlab/__pycache__ python/tests/__pycache__
