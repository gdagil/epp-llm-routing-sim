"""Discrete-event simulator (heap-based; no SimPy dependency required).

Event types
-----------
* ``arrival``         — a new request arrives from the workload.
* ``request_done``    — a request finishes (frees KV memory).
* ``metrics_scrape``  — every ``metrics_scrape_interval_s`` seconds the
  EPP polls vLLM ``/metrics``; this is when scorers see updated state.

The picker policy is fully configurable: a list of ``(scorer, weight)``
pairs plus a picker object.  The two baseline policies provided by
``picker.RoundRobinPicker`` and the full KV+Queue+Prefix combination
are exercised by the scenarios in ``tests/scenarios``.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

from .calibration import Calibration, DEFAULT
from .metrics import MetricsCollector, RequestRecord
from .pod import Pod
from .prefix_index import PrefixIndex, hash_prompt
from .scorers import PrefixCacheScorer, RequestCtx, Scorer, weighted_score
from .workload import Request, Workload


# ---------------------------------------------------------------------
# Event queue
# ---------------------------------------------------------------------
@dataclass(order=True)
class _Event:
    t: float
    seq: int
    kind: str = field(compare=False)
    payload: object = field(default=None, compare=False)


class _EventQueue:
    def __init__(self) -> None:
        self._heap: list[_Event] = []
        self._counter = itertools.count()

    def push(self, t: float, kind: str, payload: object = None) -> None:
        heapq.heappush(self._heap, _Event(t, next(self._counter), kind, payload))

    def pop(self) -> _Event:
        return heapq.heappop(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)


# ---------------------------------------------------------------------
# Picker protocol
# ---------------------------------------------------------------------
class _PickerProto:
    def pick(self, scores: Sequence[float]) -> int: ...  # noqa: E704


# ---------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------
class Simulator:
    """Run one experiment.

    Parameters
    ----------
    pods
        Pre-built list of :class:`Pod` instances.
    scorers_with_weights
        ``[(scorer, weight), ...]`` — empty list means "let the picker
        decide unilaterally" (used for round-robin baseline).
    picker
        Anything implementing ``pick(scores)``.  Round-robin pickers
        ignore the score vector.
    workload
        Iterable of :class:`Request`.
    prefix_index
        Shared index used by :class:`PrefixCacheScorer`; pass the same
        instance also held by the scorer.
    fresh_filter
        Optional callable ``pod -> bool`` filtering "stale" pods (e.g.
        not ready or with KV-util > threshold).  Default keeps every
        pod with ``ready=True`` and KV-util < 95%.
    """

    def __init__(
        self,
        pods: list[Pod],
        scorers_with_weights: Sequence[tuple[Scorer, float]],
        picker: _PickerProto,
        workload: Iterable[Request],
        prefix_index: Optional[PrefixIndex] = None,
        fresh_filter: Optional[Callable[[Pod], bool]] = None,
        calib: Calibration = DEFAULT,
        prefix_scorer_block_size: Optional[int] = None,
    ) -> None:
        self.pods = pods
        self.scorers_with_weights = list(scorers_with_weights)
        self.picker = picker
        self.workload = workload
        self.calib = calib
        self.prefix_index = prefix_index
        self.fresh_filter = fresh_filter or self._default_fresh_filter
        self.metrics = MetricsCollector(n_pods=len(pods))
        self._block_size = prefix_scorer_block_size or calib.prefix_block_bytes
        # Whether any prefix scorer is in the policy — controls whether
        # we update the index after each request.
        self._uses_prefix = any(isinstance(s, PrefixCacheScorer) for s, _ in self.scorers_with_weights)

    # ---- helpers ----------------------------------------------------
    @staticmethod
    def _default_fresh_filter(pod: Pod) -> bool:
        return pod.ready and pod.kv_cache_util_pct < 95.0

    def _hashes(self, prompt: bytes) -> list[int]:
        return hash_prompt(prompt, self._block_size, self.calib.prefix_max_blocks)

    # ---- main loop ---------------------------------------------------
    def run(self) -> MetricsCollector:
        eq = _EventQueue()

        # Push all arrival events up front (they are pre-determined by
        # the workload).  This works because the workload is finite.
        wl_iter = iter(self.workload)
        for req in wl_iter:
            eq.push(req.arrival_t, "arrival", req)
        # Determine sim end (last arrival + slack); used to bound metric scrapes.
        if eq:
            last_t = max(ev.t for ev in eq._heap)
        else:
            last_t = 0.0
        sim_end = last_t + 600.0  # 10 min extra to drain decode queues

        # Schedule first metrics scrape.
        eq.push(self.calib.metrics_scrape_interval_s, "metrics_scrape", None)

        # Schedule phantom-completion events for any pre-loaded
        # _running_reqs (used by scenarios to simulate "hot" pods).
        for pod in self.pods:
            for rec in list(pod._running_reqs):
                if rec.request_id < 0:
                    eq.push(rec.finish_t, "phantom_done", (pod, rec))

        while eq:
            ev = eq.pop()
            if ev.t > sim_end and ev.kind != "request_done":
                continue
            if ev.kind == "arrival":
                self._handle_arrival(ev.t, ev.payload, eq)  # type: ignore[arg-type]
            elif ev.kind == "request_done":
                self._handle_done(ev.t, ev.payload, eq)  # type: ignore[arg-type]
            elif ev.kind == "metrics_scrape":
                self._handle_scrape(ev.t, eq)
            elif ev.kind == "phantom_done":
                pod, rec = ev.payload  # type: ignore[misc]
                pod.complete(rec)
                if pod._true_queue_waiting > 0:
                    pod.dequeue_wait()
            else:
                raise RuntimeError(f"unknown event kind {ev.kind}")

        return self.metrics

    # ---- handlers ----------------------------------------------------
    def _handle_arrival(self, t: float, req: Request, eq: _EventQueue) -> None:
        # 1) FreshFilter
        candidates_idx = [i for i, p in enumerate(self.pods) if self.fresh_filter(p)]
        if not candidates_idx:
            candidates_idx = list(range(len(self.pods)))
        cand_pods = [self.pods[i] for i in candidates_idx]

        # 2) Score
        prefix_hashes = self._hashes(req.prompt_bytes) if (self._uses_prefix or self.prefix_index is not None) else []
        ctx = RequestCtx(
            request_id=req.request_id,
            prompt_bytes=req.prompt_bytes,
            output_tokens=req.output_tokens,
            prefix_hashes=prefix_hashes,
        )
        if self.scorers_with_weights:
            scores = weighted_score(self.scorers_with_weights, cand_pods, ctx)
        else:
            scores = [0.0] * len(cand_pods)

        # 3) Pick
        local_idx = self.picker.pick(scores)
        chosen = cand_pods[local_idx]

        # 4) Compute matched prefix tokens for stats and prefill speedup
        matched_blocks = 0
        if prefix_hashes and self.prefix_index is not None:
            matches = self.prefix_index.match_longest_prefix(prefix_hashes)
            matched_blocks = matches.get(chosen.pod_id, 0)
        # 1 block ≈ block_bytes/4 tokens (the same 4 bytes/token rule
        # used by the workload generator).
        block_tokens = max(1, self._block_size // 4)
        matched_tokens = min(req.prompt_tokens, matched_blocks * block_tokens)

        # 5) Admit
        chosen.enqueue_wait()
        chosen.dequeue_wait()  # request leaves the wait-queue immediately on admission
        rec = chosen.admit(
            request_id=req.request_id,
            prompt_tokens=req.prompt_tokens,
            output_tokens=req.output_tokens,
            cached_prefix_tokens=matched_tokens,
            now=t,
        )

        # 6) Update prefix index (PreRequest hook)
        if self.prefix_index is not None and prefix_hashes:
            self.prefix_index.add(prefix_hashes, chosen.pod_id)

        # 7) Schedule completion
        eq.push(rec.finish_t, "request_done", (chosen, rec, matched_tokens))

    def _handle_done(self, t: float, payload, eq: _EventQueue) -> None:
        chosen, rec, matched_tokens = payload
        chosen.complete(rec)
        self.metrics.add_request(
            RequestRecord(
                request_id=rec.request_id,
                pod_id=chosen.pod_id,
                arrival_t=rec.arrival_t,
                prefill_done_t=rec.prefill_done_t,
                finish_t=rec.finish_t,
                prompt_tokens=rec.prompt_tokens,
                output_tokens=rec.output_tokens,
                matched_prefix_tokens=matched_tokens,
            )
        )

    def _handle_scrape(self, t: float, eq: _EventQueue) -> None:
        for p in self.pods:
            p.snapshot_metrics()
        self.metrics.sample_queue(t, [p.running for p in self.pods])
        # Schedule next scrape if there are still events to come.
        if eq:
            eq.push(t + self.calib.metrics_scrape_interval_s, "metrics_scrape", None)
