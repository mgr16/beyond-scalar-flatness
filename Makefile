PYTHON ?= .venv/bin/python
UV ?= $(if $(wildcard .venv/bin/uv),.venv/bin/uv,uv)
PYTEST_ARGS ?=
export UV_CACHE_DIR ?= .uv-cache
export MPLCONFIGDIR ?= .cache/matplotlib
export XDG_CACHE_HOME ?= .cache

.PHONY: setup test test-light lint format smoke phase0 validate-m0 cuda-preflight pilot gate main \
	freeze transfer figures tables paper arxiv clean

setup:
	$(UV) sync --all-groups

test:
	$(PYTHON) -m pytest $(PYTEST_ARGS)

test-light:
	$(PYTHON) -m pytest -m "not parquet and not torch" $(PYTEST_ARGS)

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
	$(PYTHON) -m mypy src

format:
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

smoke:
	$(PYTHON) scripts/train_grid.py --experiment smoke --resume

phase0:
	$(PYTHON) scripts/run_phase0.py

validate-m0:
	$(PYTHON) scripts/validate_m0.py

cuda-preflight:
	$(PYTHON) scripts/cuda_preflight.py

pilot:
	$(PYTHON) scripts/train_grid.py --experiment pilot --resume

gate:
	$(PYTHON) scripts/analyze.py --phase pilot --out artifacts/metrics/gng1_report.md

main:
	$(PYTHON) scripts/train_grid.py --experiment main_fmnist --resume
	$(PYTHON) scripts/train_grid.py --experiment main_cifar10 --resume
	$(PYTHON) scripts/train_grid.py --experiment main_covertype --resume

freeze:
	$(PYTHON) scripts/novelty_audit.py --queries configs/novelty_queries.yaml \
		--out docs/novelty_recheck.md

transfer:
	$(PYTHON) scripts/final_eval.py --once --endpoints P1,P2,P3 --transfer LOAO,LODO,LOOO,LOLO

figures:
	$(PYTHON) scripts/make_figures.py

tables:
	$(PYTHON) scripts/make_tables.py

paper: figures tables
	cd paper && latexmk -pdf -interaction=nonstopmode main.tex

arxiv:
	$(PYTHON) scripts/build_arxiv.py --out artifacts/arxiv_package.tar.gz

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete
