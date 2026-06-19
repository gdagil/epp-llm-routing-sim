"""Command-line entry point: reproduce scenarios → CSVs → figures → summary.

Exposed as the ``epp-routing-sim`` console script and ``python -m epp_routing_sim``.
Deterministic: every run with the same config + seed is bit-for-bit identical.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import animate, plots, scenarios
from .config import load_config


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="epp-routing-sim",
        description="Discrete-event simulator for adaptive LLM inference routing.",
    )
    ap.add_argument("--config", default=None,
                    help="path to YAML config (default: configs/config.yaml, searched upward from CWD)")
    ap.add_argument("--only", choices=["scenarios", "figures", "all"], default="all",
                    help="which stage to run (default: all)")
    ap.add_argument("--results", default="results", help="output directory (default: ./results)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    cfg = load_config(args.config)
    results_dir = Path(args.results)
    figures_dir = results_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    plots.setup_mpl()
    print(f"config: {cfg.path}")
    print(f"seed={cfg.experiment['seed']} pods={cfg.experiment['n_pods']} "
          f"seeds={cfg.experiment['seeds']}\n")

    if args.only in ("scenarios", "all"):
        print("=== Scenarios ===")
        for fn in scenarios.ALL:
            fn(cfg, results_dir)
        print()

    if args.only in ("figures", "all"):
        print("=== Figures ===")
        plots.fig_latency_rps(cfg, results_dir, figures_dir)
        plots.fig_chr(cfg, results_dir, figures_dir)
        plots.fig_load_distribution(cfg, results_dir, figures_dir)
        plots.fig_prompt_distribution(cfg, results_dir, figures_dir)
        plots.fig_tail_latency(cfg, results_dir, figures_dir)
        animate.gif_balancing(cfg, results_dir, figures_dir)
        print()
        print("=== Multi-seed CI + summary ===")
        ci = plots.compute_multiseed_ci(cfg, results_dir)
        md = plots.write_markdown_summary(cfg, results_dir, ci)
        print(f"\nsummary table -> {md}")
        sys.stdout.buffer.write((md.read_text(encoding="utf-8") + "\n").encode("utf-8"))

    print(f"\nDone. CSVs in {results_dir}, figures in {figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
