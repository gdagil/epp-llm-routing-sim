"""Load the YAML config into a :class:`Calibration` plus experiment knobs.

Single entry point: :func:`load_config`. Everything downstream (harness,
scenarios, plots) receives the resulting :class:`Config` — no module-level
globals, so an alternate ``--config`` path is fully honoured.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .calibration import Calibration

# Repo root = parent of the routing_sim package.
_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = _ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class Config:
    """Parsed configuration: a Calibration plus raw experiment/figure dicts."""

    calibration: Calibration
    experiment: dict[str, Any] = field(default_factory=dict)
    scenarios: dict[str, Any] = field(default_factory=dict)
    figures: dict[str, Any] = field(default_factory=dict)
    path: Path = DEFAULT_CONFIG_PATH


def _build_calibration(raw: dict[str, Any]) -> Calibration:
    """Construct a Calibration, keeping only known fields and fixing types."""
    known = {f.name for f in fields(Calibration)}
    data = {k: v for k, v in raw.items() if k in known}
    # YAML lists -> tuple-of-tuples for the frozen dataclass field.
    if "prompt_mixture" in data and data["prompt_mixture"] is not None:
        data["prompt_mixture"] = tuple(tuple(x) for x in data["prompt_mixture"])
    return Calibration(**data)


def load_config(path: str | Path | None = None) -> Config:
    """Read ``config.yaml`` (or *path*) and return a :class:`Config`."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return Config(
        calibration=_build_calibration(raw.get("calibration", {})),
        experiment=raw.get("experiment", {}),
        scenarios=raw.get("scenarios", {}),
        figures=raw.get("figures", {}),
        path=cfg_path,
    )
