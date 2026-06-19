# epp-llm-routing-sim — reproduce everything with `make run`.
PY ?= python
CONFIG ?= configs/config.yaml

.PHONY: help setup run scenarios figures gif test clean

help:
	@echo "make setup      install dependencies"
	@echo "make run        run scenarios + figures + summary (CONFIG=configs/config.yaml)"
	@echo "make scenarios  run only the S1-S4 scenario CSVs"
	@echo "make figures    run only the figures + multi-seed CI"
	@echo "make test       run unit tests"
	@echo "make clean      remove generated results/ outputs"

setup:
	$(PY) -m pip install -r requirements.txt

run:
	$(PY) run.py --config $(CONFIG)

scenarios:
	$(PY) run.py --config $(CONFIG) --only scenarios

figures:
	$(PY) run.py --config $(CONFIG) --only figures

gif:
	$(PY) -c "from routing_sim.config import load_config; from routing_sim import animate, plots; from pathlib import Path; cfg=load_config('$(CONFIG)'); plots.setup_mpl(); animate.gif_balancing(cfg, Path('results'), Path('results/figures'))"

test:
	$(PY) -m pytest tests/ -v

clean:
	rm -f results/*.csv results/*.json results/*.md results/figures/*.png
