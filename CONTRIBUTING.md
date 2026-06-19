# Contributing

Thanks for your interest! This is a research/reproduction project; contributions
that improve correctness, clarity, or reproducibility are welcome.

## Development setup

```bash
git clone https://github.com/gdagil/epp-llm-routing-sim.git
cd epp-llm-routing-sim
pip install -e ".[dev,docs]"
```

## Before opening a pull request

```bash
make lint     # ruff check
make test     # pytest (20 unit tests)
make run      # full reproduction must stay deterministic (seed=42)
make docs     # mkdocs build --strict must pass
```

- Keep the simulation **deterministic**: results CSVs must be bit-for-bit
  identical on re-run with the same config and seed.
- Put new tunables in `configs/config.yaml`, not in code.
- Match the existing style; `ruff` enforces it (`make lint`).
- Update `CHANGELOG.md` under `[Unreleased]`.

## Project layout

| Path | Purpose |
|---|---|
| `epp_routing_sim/` | the package (engine, scorers, picker, CLI) |
| `configs/config.yaml` | all experiment parameters |
| `tests/` | unit tests |
| `docs/` | MkDocs documentation source |
| `results/` | generated CSVs, figures, summary |
