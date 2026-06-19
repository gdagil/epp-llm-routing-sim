"""Figure generation + summary tables. All output is PNG/CSV/Markdown.

Ported from the thesis ``run_all.py`` plot functions; the thesis-specific
LaTeX-table and PDF-mirroring code is replaced by a Markdown summary so the
repo is self-contained.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config import Config  # noqa: E402
from .harness import run_one  # noqa: E402
from .workload import Workload  # noqa: E402

# Palette aligned with the thesis diagram design system.
POLICY_STYLE = {
    "rr":       {"label": "Round Robin",     "marker": "o", "color": "#b04f2e"},
    "kv_queue": {"label": "KV+Queue",        "marker": "s", "color": "#2e8b57"},
    "full":     {"label": "KV+Queue+Prefix", "marker": "^", "color": "#2563a8"},
}


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "figure.figsize": (6.0, 4.0), "figure.dpi": 150, "savefig.dpi": 150,
        "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.3,
        "grid.linestyle": "--", "grid.color": "#1b2530",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#1b2530", "text.color": "#1b2530",
        "axes.labelcolor": "#1b2530", "xtick.color": "#1b2530", "ytick.color": "#1b2530",
    })


def _common(cfg: Config):
    e = cfg.experiment
    return e["n_pods"], e["seed"], e["seeds"], e["weights"], e["phantom"], e.get("slo_seconds", 10.0)


# ---------------------------------------------------------------------------
def fig_latency_rps(cfg: Config, results_dir: Path, figures_dir: Path) -> Path:
    n_pods, seed, _, weights, phantom, _ = _common(cfg)
    fc = cfg.figures["latency_rps"]
    rows: list[dict] = []
    for rate in fc["rates"]:
        for policy in fc["policies"]:
            s = run_one(policy=policy, rate_rps=rate, n_requests=fc["n_requests"],
                        n_pods=n_pods, seed=seed, calib=cfg.calibration,
                        shared_prefix_ratio=fc["shared_prefix_ratio"],
                        weights=weights, phantom=phantom)
            rows.append({"rate": rate, "policy": policy, "ttft": s["ttft_mean"],
                         "ttft_p95": s["ttft_p95"], "ttft_p99": s["ttft_p99"],
                         "throughput_rps": s["throughput_rps"], "cache_hit_rate": s["cache_hit_rate"]})
            print(f"[fig-latency-rps] lambda={rate} policy={policy:<8} "
                  f"TTFT={s['ttft_mean']:.3f}s CHR={s['cache_hit_rate']:.3f}")

    _write_csv(results_dir / "fig_latency_rps.csv",
               ["rate", "policy", "ttft", "ttft_p95", "ttft_p99", "throughput_rps", "cache_hit_rate"], rows)

    fig, ax = plt.subplots()
    for policy in fc["policies"]:
        st = POLICY_STYLE[policy]
        xs = [r["rate"] for r in rows if r["policy"] == policy]
        ys = [r["ttft"] for r in rows if r["policy"] == policy]
        ax.plot(xs, ys, marker=st["marker"], label=st["label"], color=st["color"], linewidth=1.4)
    ax.set_xlabel(r"Интенсивность $\lambda$, запросов/с")
    ax.set_ylabel("Среднее TTFT, с")
    ax.set_title(f"Среднее TTFT при разной нагрузке ({n_pods} пода, доля префиксов {fc['shared_prefix_ratio']})")
    ax.legend(loc="upper left")
    return _save(fig, figures_dir / "fig-latency-rps.png")


def _run_s2_multiseed(cfg: Config, results_dir: Path) -> Path:
    n_pods, _, seeds, weights, phantom, _ = _common(cfg)
    fc = cfg.figures["chr"]
    rows: list[dict] = []
    for seed in seeds:
        for ratio in fc["ratios"]:
            for policy in fc["policies"]:
                s = run_one(policy=policy, rate_rps=fc["rate_rps"], n_requests=fc["n_requests"],
                            n_pods=n_pods, seed=seed, calib=cfg.calibration,
                            shared_prefix_ratio=ratio, weights=weights, phantom=phantom)
                rows.append({"seed": seed, "shared_prefix_ratio": ratio, "policy": policy,
                             "cache_hit_rate": s["cache_hit_rate"], "ttft_mean": s["ttft_mean"]})
    _write_csv(results_dir / "s2_multiseed.csv",
               ["seed", "shared_prefix_ratio", "policy", "cache_hit_rate", "ttft_mean"], rows)
    print(f"[s2-multiseed] {len(seeds)} seeds × {len(fc['ratios'])} ratios done")
    return results_dir / "s2_multiseed.csv"


def fig_chr(cfg: Config, results_dir: Path, figures_dir: Path) -> Path:
    import pandas as pd
    import scipy.stats as stats

    _run_s2_multiseed(cfg, results_dir)
    df = pd.read_csv(results_dir / "s2_multiseed.csv")

    def _agg(col: str):
        grp = df.groupby(["shared_prefix_ratio", "policy"])[col]
        m, se, n = grp.mean(), grp.sem(), grp.count()
        return m, stats.t.ppf(0.975, df=n - 1) * se

    chr_mean, chr_ci = _agg("cache_hit_rate")
    ttft_mean, ttft_ci = _agg("ttft_mean")

    fig, ax = plt.subplots()
    for policy in cfg.figures["chr"]["policies"]:
        st = POLICY_STYLE[policy]
        m = chr_mean.xs(policy, level="policy").sort_index()
        c = chr_ci.xs(policy, level="policy").sort_index()
        xs, ys, ci = m.index.tolist(), m.values, c.values
        ax.plot(xs, ys, marker=st["marker"], label=f"{st['label']} (CHR)", color=st["color"], linewidth=1.4)
        ax.fill_between(xs, ys - ci, ys + ci, alpha=0.15, color=st["color"])
    ax.set_xlabel("Доля общих префиксов в нагрузке")
    ax.set_ylabel("Cache Hit Rate (CHR)")
    ax.set_ylim(bottom=0)

    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True); ax2.spines["top"].set_visible(False)
    for policy, marker in [("rr", "v"), ("full", "D")]:
        if policy not in cfg.figures["chr"]["policies"]:
            continue
        st = POLICY_STYLE[policy]
        m = ttft_mean.xs(policy, level="policy").sort_index()
        c = ttft_ci.xs(policy, level="policy").sort_index()
        xs, ys, ci = m.index.tolist(), m.values, c.values
        ax2.plot(xs, ys, marker=marker, label=f"{st['label']} (TTFT)", color=st["color"],
                 linestyle="--", linewidth=1.0, alpha=0.85)
        ax2.fill_between(xs, ys - ci, ys + ci, alpha=0.12, color=st["color"])
    ax2.set_ylabel("Среднее TTFT, с")
    l1, lab1 = ax.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lab1 + lab2, loc="upper left", fontsize=8)
    ax.set_title(f"CHR и TTFT vs доля общих префиксов\n({_common(cfg)[0]} пода, {len(_common(cfg)[2])} seeds, mean ± 95% ДИ)")
    return _save(fig, figures_dir / "fig-chr.png")


def fig_load_distribution(cfg: Config, results_dir: Path, figures_dir: Path) -> Path:
    n_pods, seed, _, weights, phantom, _ = _common(cfg)
    fc = cfg.figures["load_distribution"]
    seed_load = {fc["hot_pod"]: fc["hot_pod_load"]}
    rr = run_one(policy="rr", rate_rps=fc["rate_rps"], n_requests=fc["n_requests"], n_pods=n_pods,
                 seed=seed, calib=cfg.calibration, shared_prefix_ratio=fc["shared_prefix_ratio"],
                 pod_seed_load=seed_load, weights=weights, phantom=phantom)
    full = run_one(policy="full", rate_rps=fc["rate_rps"], n_requests=fc["n_requests"], n_pods=n_pods,
                   seed=seed, calib=cfg.calibration, shared_prefix_ratio=fc["shared_prefix_ratio"],
                   pod_seed_load=seed_load, weights=weights, phantom=phantom)

    pods = list(range(n_pods)); width = 0.38
    fig, ax = plt.subplots()
    b_rr = ax.bar([p - width / 2 for p in pods], rr["per_pod_count"], width,
                  label=POLICY_STYLE["rr"]["label"], color=POLICY_STYLE["rr"]["color"])
    b_full = ax.bar([p + width / 2 for p in pods], full["per_pod_count"], width,
                    label=POLICY_STYLE["full"]["label"], color=POLICY_STYLE["full"]["color"])
    ymax = max(max(rr["per_pod_count"]), max(full["per_pod_count"]))
    for bars in (b_rr, b_full):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + ymax * 0.01, f"{int(h)}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Идентификатор пода")
    ax.set_ylabel(f"Обслужено запросов (всего {fc['n_requests']})")
    ax.set_title(f"Распределение нагрузки по подам (под {fc['hot_pod']} — горячий старт)")
    ax.set_xticks(pods); ax.set_xticklabels([f"Под {i}" for i in pods])
    ax.set_ylim(0, ymax * 1.18)
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", borderaxespad=0)
    ax.grid(True, axis="y", alpha=0.3)
    _write_csv(results_dir / "fig_load_distribution.csv", ["pod_id", "rr", "full"],
               [{"pod_id": p, "rr": a, "full": b} for p, a, b in zip(pods, rr["per_pod_count"], full["per_pod_count"])])
    return _save(fig, figures_dir / "fig-load-distribution.png")


def fig_prompt_distribution(cfg: Config, results_dir: Path, figures_dir: Path) -> Path:
    fc = cfg.figures["prompt_distribution"]
    wl = Workload(rate_rps=fc["rate_rps"], n_requests=fc["n_requests"], seed=cfg.experiment["seed"],
                  shared_prefix_ratio=fc["shared_prefix_ratio"], calib=cfg.calibration)
    arr = np.array([r.prompt_tokens for r in wl])
    p50, p95, p99 = np.percentile(arr, [50, 95, 99])
    clip_val = max(p99, 8192.0)
    arr_clipped = arr[arr <= clip_val]
    tail_pct = 100.0 * (len(arr) - len(arr_clipped)) / len(arr)

    fig, ax = plt.subplots()
    bins = np.logspace(np.log10(64), np.log10(clip_val), 35)
    counts, _, _ = ax.hist(arr_clipped, bins=bins, color="#2563a8", alpha=0.80, edgecolor="white")
    ax.set_xscale("log")
    for val, col, ls, lbl in [(p50, "#2e8b57", ":", f"p50 = {int(p50)} ток."),
                              (p95, "#b04f2e", "--", f"p95 = {int(p95)} ток."),
                              (p99, "#6a1520", "--", f"p99 = {int(p99)} ток.")]:
        if val <= clip_val:
            ax.axvline(val, color=col, linestyle=ls, linewidth=1.2, label=lbl)
    y_max = float(counts.max()) if len(counts) > 0 else 50.0
    ax.annotate(f"Хвост > p99 отсечён\n({tail_pct:.1f}% запросов)",
                xy=(clip_val, y_max * 0.05), xytext=(clip_val * 0.45, y_max * 0.6),
                fontsize=8, color="#6a7785",
                arrowprops=dict(arrowstyle="->", color="#6a7785", lw=0.8), ha="right")
    ax.set_xlabel("Длина промпта, токенов (log-шкала)")
    ax.set_ylabel("Число запросов")
    ax.set_title("Распределение длин промптов (bimodal mixture, ось X до p99)")
    ax.grid(True, alpha=0.3, which="both"); ax.legend(fontsize=8)

    hist, edges = np.histogram(arr, bins=bins)
    _write_csv(results_dir / "fig_prompt_distribution.csv", ["bin_lo", "bin_hi", "count"],
               [{"bin_lo": edges[i], "bin_hi": edges[i + 1], "count": c} for i, c in enumerate(hist)])
    return _save(fig, figures_dir / "fig-prompt-distribution.png")


def fig_tail_latency(cfg: Config, results_dir: Path, figures_dir: Path) -> Path:
    n_pods, seed, _, weights, phantom, _ = _common(cfg)
    fc = cfg.figures["tail_latency"]
    rows: list[dict] = []
    for policy in fc["policies"]:
        s = run_one(policy=policy, rate_rps=fc["rate_rps"], n_requests=fc["n_requests"], n_pods=n_pods,
                    seed=seed, calib=cfg.calibration, shared_prefix_ratio=fc["shared_prefix_ratio"],
                    weights=weights, phantom=phantom)
        rows.append({"policy": policy, "p50": s["ttft_p50"], "p95": s["ttft_p95"],
                     "p99": s["ttft_p99"], "mean": s["ttft_mean"]})

    x = np.arange(3); width = 0.27
    fig, ax = plt.subplots()
    for i, policy in enumerate(fc["policies"]):
        st = POLICY_STYLE[policy]
        row = next(r for r in rows if r["policy"] == policy)
        vals = [row["p50"], row["p95"], row["p99"]]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=st["label"], color=st["color"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(["p50", "p95", "p99"])
    ax.set_ylabel("TTFT, с")
    ax.set_title(f"Хвостовая латентность TTFT ({n_pods} пода, " + r"$\lambda$=" + f"{int(fc['rate_rps'])} запросов/с)")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)
    _write_csv(results_dir / "fig_tail_latency.csv", ["policy", "p50", "p95", "p99", "mean"], rows)
    return _save(fig, figures_dir / "fig-tail-latency.png")


# ---------------------------------------------------------------------------
# Multi-seed CI over S1 + Markdown comparison table
# ---------------------------------------------------------------------------
TRACKED = ["ttft_mean", "ttft_p95", "cache_hit_rate", "load_variance_mean",
           "slo_attainment_10s", "sustained_rps_slo_10s"]


def compute_multiseed_ci(cfg: Config, results_dir: Path) -> dict:
    import scipy.stats as stats
    n_pods, _, seeds, weights, phantom, _ = _common(cfg)
    sc = cfg.scenarios["s1_uniform_vs_skewed"]
    raw_rows: list[dict] = []
    accum: dict[tuple, list] = {}
    for seed in seeds:
        for mode in ["uniform", "skewed"]:
            seed_load = {0: sc["skew_queue"]} if mode == "skewed" else None
            for policy in sc["policies"]:
                s = run_one(policy=policy, rate_rps=sc["rate_rps"], n_requests=sc["n_requests"],
                            n_pods=n_pods, seed=seed, calib=cfg.calibration,
                            shared_prefix_ratio=sc["shared_prefix_ratio"], pod_seed_load=seed_load,
                            weights=weights, phantom=phantom)
                row = {"seed": seed, "mode": mode, "policy": policy}
                for m in TRACKED:
                    row[m] = s.get(m, float("nan"))
                    accum.setdefault((mode, policy, m), []).append(row[m])
                raw_rows.append(row)
    _write_csv(results_dir / "multiseed_raw.csv", ["seed", "mode", "policy"] + TRACKED, raw_rows)

    ci: dict[tuple, dict] = {}
    for key, vals in accum.items():
        arr = [v for v in vals if v == v]
        n = len(arr)
        if n < 2:
            ci[key] = {"mean": arr[0] if arr else float("nan"), "ci95": float("nan")}
            continue
        m = sum(arr) / n
        se = (sum((x - m) ** 2 for x in arr) / (n * (n - 1))) ** 0.5
        ci[key] = {"mean": m, "ci95": stats.t.ppf(0.975, df=n - 1) * se}
    _write_csv(results_dir / "comparison_summary_ci.csv", ["mode", "policy", "metric", "mean", "ci95"],
               [{"mode": k[0], "policy": k[1], "metric": k[2], "mean": v["mean"], "ci95": v["ci95"]}
                for k, v in sorted(ci.items())])
    print(f"[multiseed] CI computed over {len(seeds)} seeds")
    return ci


def write_markdown_summary(cfg: Config, results_dir: Path, ci: dict) -> Path:
    """Write results/summary.md — headline RR vs Full comparison for the README."""
    specs = [
        ("Среднее TTFT, с (равномерн.)", "ttft_mean", "uniform", "{:.3f}"),
        ("Среднее TTFT, с (перекос)",    "ttft_mean", "skewed",  "{:.3f}"),
        ("TTFT p95, с (равномерн.)",     "ttft_p95",  "uniform", "{:.3f}"),
        ("CHR (равномерн.)",             "cache_hit_rate", "uniform", "{:.3f}"),
        ("Дисперсия нагрузки (перекос)", "load_variance_mean", "skewed", "{:.2f}"),
        ("Эфф. RPS @ SLO 10 с (перекос)", "sustained_rps_slo_10s", "skewed", "{:.2f}"),
    ]

    def cell(mode, policy, metric, fmt):
        v = ci.get((mode, policy, metric))
        if not v or v["mean"] != v["mean"]:
            return "—"
        if v["ci95"] == v["ci95"]:
            return f"{fmt.format(v['mean'])} ± {fmt.format(v['ci95'])}"
        return fmt.format(v["mean"])

    lines = ["| Метрика | Round Robin | KV+Queue | KV+Queue+Prefix | Δ Full/RR |",
             "|---|---|---|---|---|"]
    for label, metric, mode, fmt in specs:
        rr = ci.get((mode, "rr", metric)); full = ci.get((mode, "full", metric))
        delta = "—"
        if rr and full and rr["mean"] and rr["mean"] == rr["mean"] and rr["mean"] != 0:
            d = 100 * (full["mean"] - rr["mean"]) / rr["mean"]
            delta = f"{d:+.1f}%"
        lines.append(f"| {label} | {cell(mode,'rr',metric,fmt)} | {cell(mode,'kv_queue',metric,fmt)} "
                     f"| {cell(mode,'full',metric,fmt)} | {delta} |")
    out = results_dir / "summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader(); w.writerows(rows)


def _save(fig, path: Path) -> Path:
    fig.savefig(path)
    plt.close(fig)
    return path
