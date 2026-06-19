"""Single-run harness: build pods + policy + workload, run one experiment.

Ported from the thesis test bench (``scenarios/_common.py``). The only
changes are that the scorer weights, picker epsilon and phantom-load shape
now come from the YAML config instead of being hard-coded.
"""

from __future__ import annotations

import numpy as np

from .calibration import DEFAULT, Calibration
from .picker import MaxEpsilonPicker, RoundRobinPicker
from .pod import Pod, _RunningReq
from .prefix_index import PrefixIndex
from .scorers import KvCacheScorer, PrefixCacheScorer, QueueScorer, Scorer
from .simulator import Simulator
from .workload import Workload

# Default scorer weights (sum = 6.0, unnormalised — the picker ranks relatively).
DEFAULT_WEIGHTS = {"kvcache": 0.5, "queue": 2.5, "prefix": 3.0}
# Default "hot pod" phantom-request shape.
DEFAULT_PHANTOM = {
    "prompt_tokens": 1024,
    "output_tokens": 256,
    "finish_step_s": 2.0,
    "prefill_backlog_s": 2.0,
}


def make_pods(n: int, calib: Calibration) -> list[Pod]:
    return [Pod(pod_id=i, calib=calib) for i in range(n)]


def make_policy(
    name: str,
    rng: np.random.Generator,
    prefix_index: PrefixIndex,
    weights: dict[str, float],
    calib: Calibration,
) -> tuple[list[tuple[Scorer, float]], object, PrefixIndex | None]:
    """Return ``(scorers_with_weights, picker, index_to_share)``."""
    if name == "rr":
        return ([], RoundRobinPicker(), prefix_index)

    if name == "kv_queue":
        scorers = [
            (KvCacheScorer(), weights["kvcache"]),
            (QueueScorer(), weights["queue"]),
        ]
        return (scorers, MaxEpsilonPicker(rng=rng, epsilon=calib.picker_epsilon), prefix_index)

    if name == "full":
        scorers = [
            (KvCacheScorer(), weights["kvcache"]),
            (QueueScorer(), weights["queue"]),
            (PrefixCacheScorer(prefix_index), weights["prefix"]),
        ]
        return (scorers, MaxEpsilonPicker(rng=rng, epsilon=calib.picker_epsilon), prefix_index)

    raise ValueError(f"unknown policy {name!r}")


def _seed_hot_pods(
    pods: list[Pod],
    pod_seed_load: dict[int, int],
    phantom: dict,
) -> None:
    """Pre-load pods with phantom in-flight requests (the "hot pod" condition).

    Each phantom request holds KV memory and forces new prefill to wait,
    making the hot pod genuinely slower (so RR pays a real price) and
    detectable via KV/Queue metrics (so smart routing can win).
    """
    finish_step = float(phantom["finish_step_s"])
    backlog_s = float(phantom["prefill_backlog_s"])
    p_tok = int(phantom["prompt_tokens"])
    o_tok = int(phantom["output_tokens"])

    for pod_id, q in pod_seed_load.items():
        pod = pods[pod_id]
        for k in range(q):
            rec = _RunningReq(
                request_id=-(pod_id * 10000 + k + 1),
                prompt_tokens=p_tok,
                output_tokens=o_tok,
                prefill_done_t=backlog_s if k == 0 else 0.0,
                finish_t=(k + 1) * finish_step,
                arrival_t=0.0,
                cached_prefix_tokens=0,
            )
            pod._running_reqs.append(rec)
            pod._kv_tokens_in_use += p_tok + o_tok
        pod._true_running = len(pod._running_reqs)
        pod.running = pod._true_running  # initial snapshot
        pod._recompute_true_kv_util()
        for _ in range(q // 4):
            pod.enqueue_wait()
        pod.snapshot_metrics()


def run_one(
    *,
    policy: str,
    rate_rps: float,
    n_requests: int,
    n_pods: int,
    seed: int,
    calib: Calibration = DEFAULT,
    shared_prefix_ratio: float = 0.0,
    pod_seed_load: dict[int, int] | None = None,
    weights: dict[str, float] | None = None,
    phantom: dict | None = None,
) -> dict[str, float]:
    """Run one experiment and return its summary dict (plus metadata)."""
    weights = weights or DEFAULT_WEIGHTS
    phantom = phantom or DEFAULT_PHANTOM

    rng = np.random.default_rng(seed)
    pods = make_pods(n_pods, calib)
    if pod_seed_load:
        _seed_hot_pods(pods, pod_seed_load, phantom)

    index = PrefixIndex(max_size=calib.prefix_lru_size)
    scorers_w, picker, _ = make_policy(policy, rng, index, weights, calib)
    workload = Workload(
        rate_rps=rate_rps,
        n_requests=n_requests,
        seed=seed,
        shared_prefix_ratio=shared_prefix_ratio,
        calib=calib,
    )
    sim = Simulator(
        pods=pods,
        scorers_with_weights=scorers_w,
        picker=picker,
        workload=workload,
        prefix_index=index,
        calib=calib,
    )
    metrics = sim.run()
    summary = metrics.summary()
    summary["policy"] = policy
    summary["rate_rps_target"] = rate_rps
    summary["shared_prefix_ratio"] = shared_prefix_ratio
    summary["per_pod_count"] = list(metrics.per_pod_count)
    summary["queue_samples"] = metrics.queue_samples
    summary["sample_times"] = metrics.sample_times
    return summary
