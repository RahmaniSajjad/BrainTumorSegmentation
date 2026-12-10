# Single-point volumetric brain-tumour segmentation
# Convenience targets. Everything is plain shell underneath.

SHELL := /bin/bash
PY ?= python3
REPO := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
export PYTHONPATH := $(REPO)/src:$(REPO)

.PHONY: help install install-cpu sam2 test lint lint-strict verify checksums clean distclean data

help:
	@echo "make install       create .venv and install the GPU environment + SAM 2.1"
	@echo "make install-cpu   create .venv and install the CPU tooling environment"
	@echo "make sam2          clone SAM 2.1 at the pinned commit and pip install -e it"
	@echo "make test          run the unit and integration tests"
	@echo "make lint          ruff check"
	@echo "make verify        verify every headline number against the frozen artifacts"
	@echo "make checksums     refresh artifacts/CHECKSUMS.sha256"
	@echo "make clean         remove caches and build products"
	@echo "make data          print the BraTS 2021 download instructions"

install:
	$(PY) -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements/method.txt
	PIP=.venv/bin/pip bash scripts/setup_env.sh

install-cpu:
	$(PY) -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements/method-cpu.txt -r requirements/dev.txt

sam2:
	bash scripts/setup_env.sh

test:
	PYTHONPATH=src:$(REPO) $(PY) -m unittest discover -s tests -v
	PYTHONPATH=src:$(REPO) $(PY) scripts/test_modules.py
	PYTHONPATH=src:$(REPO) $(PY) scripts/test_fusion_train.py

lint:
	ruff check src scripts tests tools

lint-strict:
	ruff check --select E,F,I,UP,B --ignore E501,E741,B008 src scripts tests tools || true

verify:
	$(PY) scripts/verify_results.py
	$(PY) scripts/check_repo.py

checksums:
	bash scripts/make_checksums.sh

clean:
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache

distclean: clean
	rm -rf .venv .venv-preproc env/sam2_repo __pycache__ .pytest_cache .ruff_cache

data:
	@sed -n '1,200p' docs/DATA.md
