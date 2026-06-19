# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/), and the project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Packaging via `pyproject.toml` (PEP 621): installable package, `epp-routing-sim`
  console script, `python -m epp_routing_sim` entry point.
- MkDocs Material documentation site with rich theory (problem formalization,
  scoring model, scorers/picker, worked example) deployed to GitHub Pages.
- GitHub Actions: CI (ruff + pytest on Python 3.10–3.12) and docs deployment.
- `ruff` lint configuration; `CONTRIBUTING.md`; this changelog.

### Changed
- Renamed import package `routing_sim` → `epp_routing_sim`.
- Reworked config loader to discover `configs/config.yaml` by upward search,
  so the CLI works from any subdirectory and from an editable install.
- `requirements.txt` now points at `pyproject.toml` extras (single source of truth).

## [0.1.0]

### Added
- Initial standalone DES simulator extracted from the thesis test bench:
  KV/Queue/Prefix scorers, Max-Epsilon picker, discrete-event engine.
- YAML-driven configuration (calibration + scenarios + figures).
- Scenarios S1–S4, five figures, balancing GIF, multi-seed CI, Markdown summary.
- Unit tests for scorers; Russian README with measurements and graphs.
