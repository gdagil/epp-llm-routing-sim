"""The four reproducible scenarios (S1–S4), driven entirely by config.

Each ``run_sN(cfg, out_dir)`` writes one CSV to *out_dir* and returns its
path. Parameters come from ``cfg.scenarios[...]``; nothing is hard-coded.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import replace
from pathlib import Path

from .config import Config
from .harness import run_one


def _exp(cfg: Config):
    e = cfg.experiment
    return e["seed"], e["n_pods"], e["weights"], e["phantom"]


def run_s1(cfg: Config, out_dir: Path) -> Path:
    """S1 — uniform vs skewed initial load, three policies."""
    seed, n_pods, weights, phantom = _exp(cfg)
    sc = cfg.scenarios["s1_uniform_vs_skewed"]
    rows: list[dict] = []
    for mode in ["uniform", "skewed"]:
        seed_load = {0: sc["skew_queue"]} if mode == "skewed" else None
        for policy in sc["policies"]:
            s = run_one(
                policy=policy, rate_rps=sc["rate_rps"], n_requests=sc["n_requests"],
                n_pods=n_pods, seed=seed, calib=cfg.calibration,
                shared_prefix_ratio=sc["shared_prefix_ratio"],
                pod_seed_load=seed_load, weights=weights, phantom=phantom,
            )
            rows.append({
                "scenario": "s1", "mode": mode, "policy": policy,
                "n_requests": int(s["n_requests"]),
                "ttft_mean": s["ttft_mean"], "ttft_p50": s["ttft_p50"],
                "ttft_p95": s["ttft_p95"], "tpot_mean": s["tpot_mean"],
                "throughput_rps": s["throughput_rps"], "cache_hit_rate": s["cache_hit_rate"],
                "load_variance_mean": s["load_variance_mean"],
                "slo_attainment_10s": s["slo_attainment_10s"],
                "sustained_rps_slo_10s": s["sustained_rps_slo_10s"],
                "per_pod_count": json.dumps(s["per_pod_count"]),
            })
            print(f"[s1] mode={mode:<7} policy={policy:<8} "
                  f"TTFT={s['ttft_mean']:.3f}s CHR={s['cache_hit_rate']:.3f} "
                  f"LoadVar={s['load_variance_mean']:.2f}")

    out = out_dir / "s1_uniform_vs_skewed.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    (out_dir / "s1_pod_load.json").write_text(json.dumps(rows, indent=2))
    return out


def run_s2(cfg: Config, out_dir: Path) -> Path:
    """S2 — sweep of shared-prefix ratio; CHR and mean TTFT for full vs rr."""
    seed, n_pods, weights, phantom = _exp(cfg)
    sc = cfg.scenarios["s2_shared_prefix"]
    rows: list[dict] = []
    for ratio in sc["ratios"]:
        for policy in sc["policies"]:
            s = run_one(
                policy=policy, rate_rps=sc["rate_rps"], n_requests=sc["n_requests"],
                n_pods=n_pods, seed=seed, calib=cfg.calibration,
                shared_prefix_ratio=ratio, weights=weights, phantom=phantom,
            )
            rows.append({
                "scenario": "s2", "shared_prefix_ratio": ratio, "policy": policy,
                "ttft_mean": s["ttft_mean"], "cache_hit_rate": s["cache_hit_rate"],
                "throughput_rps": s["throughput_rps"],
            })
            print(f"[s2] ratio={ratio:.1f} policy={policy:<4} "
                  f"CHR={s['cache_hit_rate']:.3f} TTFT={s['ttft_mean']:.3f}s")

    out = out_dir / "s2_shared_prefix.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    return out


def run_s3(cfg: Config, out_dir: Path) -> Path:
    """S3 — short (256 tok) vs long (4096 tok) prompts; narrow lognormal band."""
    seed, n_pods, weights, phantom = _exp(cfg)
    sc = cfg.scenarios["s3_short_vs_long"]
    rows: list[dict] = []
    for band in sc["bands"]:
        median = int(band["median_tokens"])
        calib = replace(
            cfg.calibration,
            prompt_mixture=(),
            prompt_len_log_mean=math.log(median),
            prompt_len_log_sigma=sc["narrow_sigma"],
            prompt_len_min=max(64, median // 2),
            prompt_len_max=min(8192, median * 2),
        )
        for policy in ["rr", "full"]:
            s = run_one(
                policy=policy, rate_rps=band["rate_rps"], n_requests=sc["n_requests"],
                n_pods=n_pods, seed=seed, calib=calib,
                shared_prefix_ratio=sc["shared_prefix_ratio"],
                weights=weights, phantom=phantom,
            )
            rows.append({
                "scenario": "s3", "prompt_size": band["label"], "median_tokens": median,
                "policy": policy, "ttft_mean": s["ttft_mean"], "tpot_mean": s["tpot_mean"],
                "throughput_rps": s["throughput_rps"], "cache_hit_rate": s["cache_hit_rate"],
            })
            print(f"[s3] {band['label']:<5} (~{median} tok) policy={policy:<4} "
                  f"TTFT={s['ttft_mean']:.3f}s CHR={s['cache_hit_rate']:.3f}")

    out = out_dir / "s3_short_vs_long.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    return out


def run_s4(cfg: Config, out_dir: Path) -> Path:
    """S4 — pure Round Robin baseline (canonical reference point)."""
    seed, n_pods, weights, phantom = _exp(cfg)
    sc = cfg.scenarios["s4_baseline_rr"]
    s = run_one(
        policy="rr", rate_rps=sc["rate_rps"], n_requests=sc["n_requests"],
        n_pods=n_pods, seed=seed, calib=cfg.calibration,
        shared_prefix_ratio=sc["shared_prefix_ratio"], weights=weights, phantom=phantom,
    )
    row = {
        "scenario": "s4", "policy": "rr", "n_requests": int(s["n_requests"]),
        "ttft_mean": s["ttft_mean"], "ttft_p50": s["ttft_p50"], "ttft_p95": s["ttft_p95"],
        "tpot_mean": s["tpot_mean"], "throughput_rps": s["throughput_rps"],
        "cache_hit_rate": s["cache_hit_rate"], "load_variance_mean": s["load_variance_mean"],
        "per_pod_count": json.dumps(s["per_pod_count"]),
    }
    print(f"[s4] RR baseline TTFT={s['ttft_mean']:.3f}s P95={s['ttft_p95']:.3f}s "
          f"LoadVar={s['load_variance_mean']:.2f}")
    out = out_dir / "s4_baseline_rr.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        w.writeheader(); w.writerow(row)
    return out


ALL = [run_s1, run_s2, run_s3, run_s4]
