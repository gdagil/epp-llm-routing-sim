"""vLLM pod model.

Each :class:`Pod` exposes the metrics surface that the EPP-router
consumes (KV-cache utilisation %, waiting queue length, running
requests count) and a :py:meth:`process_request` method that advances
its internal state when a request is dispatched to it.

The pod tracks two timestamps per request:

* ``prefill_done_t`` -- when the first token can be emitted.
* ``finish_t`` -- when the entire output sequence has been decoded.

Multiple requests can be in the *running* set simultaneously; vLLM
batches them so the per-request decode rate degrades roughly linearly
with batch size.  We model this with a simple proportional slowdown.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .calibration import Calibration, DEFAULT


@dataclass
class _RunningReq:
    request_id: int
    prompt_tokens: int
    output_tokens: int
    prefill_done_t: float
    finish_t: float
    arrival_t: float
    cached_prefix_tokens: int


@dataclass
class Pod:
    """Discrete-event model of one vLLM replica."""

    pod_id: int
    calib: Calibration = field(default_factory=lambda: DEFAULT)

    # Observable state (refreshed by metrics scrape).
    kv_cache_util_pct: float = 0.0  # [0, 100]
    queue_waiting: int = 0
    running: int = 0  # observed running count (snapshot)
    ready: bool = True

    # Internal "true" state (updated continuously, but only revealed to
    # the scorer at metrics-scrape ticks via ``snapshot_metrics``).
    _true_kv_util_pct: float = 0.0
    _true_queue_waiting: int = 0
    _true_running: int = 0  # actual running count, updated in admit/complete
    _running_reqs: list[_RunningReq] = field(default_factory=list)

    # Total tokens currently held in KV-cache (for utilisation calc).
    _kv_tokens_in_use: int = 0

    # ---- Helpers ------------------------------------------------------
    def _kv_capacity_tokens(self) -> int:
        return self.calib.kv_cache_total_blocks * self.calib.kv_cache_block_tokens

    def _recompute_true_kv_util(self) -> None:
        cap = self._kv_capacity_tokens()
        self._true_kv_util_pct = 100.0 * self._kv_tokens_in_use / cap

    def snapshot_metrics(self) -> None:
        """Copy *true* state into the observable state.

        Called by the simulator at every ``metrics_scrape_interval_s``
        tick to model the polling delay between vLLM and EPP.
        """
        self.kv_cache_util_pct = self._true_kv_util_pct
        self.queue_waiting = self._true_queue_waiting
        self.running = self._true_running

    # ---- Request lifecycle -------------------------------------------
    def estimate_prefill_seconds(self, prompt_tokens: int, cached_prefix_tokens: int) -> float:
        """Estimate prefill time given a prefix-cache hit of ``cached_prefix_tokens``."""
        new_tokens = max(0, prompt_tokens - cached_prefix_tokens)
        return new_tokens / self.calib.prefill_tokens_per_sec

    def estimate_decode_seconds(self, output_tokens: int, batch_size: int) -> float:
        """Estimate decode time, applying a linear-batch slowdown."""
        # vLLM batches; per-request token rate scales as ~ 1/sqrt(batch)
        # in practice, but we use a gentler 1/(1+0.05*(batch-1)) model.
        rate = self.calib.decode_tokens_per_sec / (1.0 + 0.05 * max(0, batch_size - 1))
        return output_tokens / max(rate, 1.0)

    def admit(
        self,
        request_id: int,
        prompt_tokens: int,
        output_tokens: int,
        cached_prefix_tokens: int,
        now: float,
    ) -> _RunningReq:
        """Dispatch a request: schedule prefill, then decode.

        Returns the running-request descriptor, which is also stored in
        ``self._running_reqs`` until ``complete`` is called.
        """
        # Prefill is serial: queue behind any in-flight prefill via the
        # latest prefill_done_t in the running set.
        prefill_ready_t = now
        for r in self._running_reqs:
            prefill_ready_t = max(prefill_ready_t, r.prefill_done_t)

        prefill_dur = self.estimate_prefill_seconds(prompt_tokens, cached_prefix_tokens)
        prefill_done_t = prefill_ready_t + prefill_dur

        batch_size = len(self._running_reqs) + 1
        decode_dur = self.estimate_decode_seconds(output_tokens, batch_size)
        finish_t = prefill_done_t + decode_dur

        rec = _RunningReq(
            request_id=request_id,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            prefill_done_t=prefill_done_t,
            finish_t=finish_t,
            arrival_t=now,
            cached_prefix_tokens=cached_prefix_tokens,
        )
        self._running_reqs.append(rec)
        self._true_running = len(self._running_reqs)

        # KV tokens held = prompt + half of output on average.  We add
        # the full prompt now and the rest gradually; for simulator
        # purposes we use prompt + output as an upper bound.
        self._kv_tokens_in_use += prompt_tokens + output_tokens
        self._recompute_true_kv_util()
        return rec

    def complete(self, rec: _RunningReq) -> None:
        """Finalise a request: free KV memory, decrement running."""
        try:
            self._running_reqs.remove(rec)
        except ValueError:
            return
        self._true_running = len(self._running_reqs)
        self._kv_tokens_in_use -= rec.prompt_tokens + rec.output_tokens
        if self._kv_tokens_in_use < 0:
            self._kv_tokens_in_use = 0
        self._recompute_true_kv_util()

    def enqueue_wait(self) -> None:
        self._true_queue_waiting += 1

    def dequeue_wait(self) -> None:
        if self._true_queue_waiting > 0:
            self._true_queue_waiting -= 1
