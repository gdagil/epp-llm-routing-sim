# epp-llm-routing-sim — reproduce everything with `make run`.
PY ?= python
CONFIG ?= configs/config.yaml

.PHONY: help setup run scenarios figures gif test lint docs docs-serve clean

help:
	@echo "make setup       install the package + dev/docs extras (editable)"
	@echo "make run         run scenarios + figures + summary (CONFIG=configs/config.yaml)"
	@echo "make scenarios   run only the S1-S4 scenario CSVs"
	@echo "make figures     run only the figures + multi-seed CI"
	@echo "make gif         (re)generate the balancing animation"
	@echo "make test        run unit tests"
	@echo "make lint        run ruff"
	@echo "make docs        build the MkDocs site into ./site"
	@echo "make docs-serve  live-preview the docs at http://127.0.0.1:8000"
	@echo "make clean       remove generated results/ outputs"

setup:
	$(PY) -m pip install -e ".[dev,docs]"

run:
	$(PY) -m epp_routing_sim --config $(CONFIG)

scenarios:
	$(PY) -m epp_routing_sim --config $(CONFIG) --only scenarios

figures:
	$(PY) -m epp_routing_sim --config $(CONFIG) --only figures

gif:
	$(PY) -c "from epp_routing_sim.config import load_config; from epp_routing_sim import animate, plots; from pathlib import Path; cfg=load_config('$(CONFIG)'); plots.setup_mpl(); animate.gif_balancing(cfg, Path('results'), Path('results/figures'))"

test:
	$(PY) -m pytest tests/ -v

lint:
	$(PY) -m ruff check epp_routing_sim tests

docs:
	$(PY) -m mkdocs build --strict

docs-serve:
	$(PY) -m mkdocs serve

clean:
	rm -f results/*.csv results/*.json results/*.md results/figures/*.png
