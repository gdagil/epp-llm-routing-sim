"""Animated GIF: per-pod load over model time, Round Robin vs full scoring.

Uses the per-pod queue samples the simulator already records to show the
"hot pod" being drained by the adaptive policy while Round Robin keeps
piling requests onto it. Output: ``results/figures/balancing.gif``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from .config import Config  # noqa: E402
from .harness import run_one  # noqa: E402

_RR = "#b04f2e"
_FULL = "#2563a8"
_HOT = "#d9a441"


def gif_balancing(cfg: Config, results_dir: Path, figures_dir: Path,
                  n_requests: int = 3000, n_frames: int = 60, fps: int = 12) -> Path:
    """Render the balancing GIF and return its path."""
    e = cfg.experiment
    fc = cfg.figures["load_distribution"]
    hot = fc["hot_pod"]
    seed_load = {hot: fc["hot_pod_load"]}
    n_pods = e["n_pods"]

    runs = {}
    for policy in ("rr", "full"):
        s = run_one(policy=policy, rate_rps=fc["rate_rps"], n_requests=n_requests,
                    n_pods=n_pods, seed=e["seed"], calib=cfg.calibration,
                    shared_prefix_ratio=fc["shared_prefix_ratio"], pod_seed_load=seed_load,
                    weights=e["weights"], phantom=e["phantom"])
        runs[policy] = (s["sample_times"], s["queue_samples"])

    # Align both series and subsample to n_frames.
    m = min(len(runs["rr"][1]), len(runs["full"][1]))
    stride = max(1, m // n_frames)
    idx = list(range(0, m, stride))
    ymax = max(max(max(row) for row in runs[p][1][:m]) for p in ("rr", "full")) or 1

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.0), sharey=True)
    pods = list(range(n_pods))
    titles = {"rr": "Round Robin", "full": "KV+Queue+Prefix"}
    colors = {"rr": _RR, "full": _FULL}
    fig.suptitle(f"Балансировка нагрузки во времени (под {hot} — горячий старт)", fontsize=12)
    # Single, reusable artists (created once — avoids stacking each frame).
    time_text = fig.text(0.5, 0.02, "", ha="center", fontsize=9, color="#6a7785")

    def draw(frame_i: int):
        i = idx[frame_i]
        t = runs["rr"][0][i] if i < len(runs["rr"][0]) else runs["rr"][0][-1]
        for ax, policy in zip(axes, ("rr", "full")):
            ax.clear()
            row = runs[policy][1][i]
            bar_colors = [_HOT if p == hot else colors[policy] for p in pods]
            ax.bar(pods, row, color=bar_colors, edgecolor="white")
            ax.set_title(titles[policy], fontsize=11, color=colors[policy])
            ax.set_xticks(pods)
            ax.set_xticklabels([f"Под {p}" for p in pods], fontsize=9)
            ax.set_ylim(0, ymax * 1.1)
            ax.grid(True, axis="y", alpha=0.3, linestyle="--")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        axes[0].set_ylabel("Активных запросов на поде")
        time_text.set_text(f"модельное время: {t:.1f} с")
        return []

    anim = FuncAnimation(fig, draw, frames=len(idx), blit=False)
    out = figures_dir / "balancing.gif"
    anim.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"[gif] {out.name}: {len(idx)} кадров, {n_pods} пода")
    return out
