"""Scorers — direct ports of the Go implementations.

Every formula here is documented in
``docs/analysis/02-scoring-formulas.md`` and Chapter 2 of the thesis.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .pod import Pod
from .prefix_index import PrefixIndex


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


@dataclass
class RequestCtx:
    """Per-request context handed to the scorers.

    ``prefix_hashes`` is precomputed once per request by the simulator
    and shared across pods, exactly like the EPP scheduler does.
    """

    request_id: int
    prompt_bytes: bytes
    output_tokens: int
    prefix_hashes: list[int]


# ---------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------
class Scorer(ABC):
    name: str = "scorer"

    @abstractmethod
    def score(self, pods: Sequence[Pod], ctx: RequestCtx) -> list[float]:
        """Return a per-pod score in :math:`[0, 1]` (clamping happens in
        :func:`weighted_score`)."""


# ---------------------------------------------------------------------
# KvCache: r = 1 - G_i / 100
# ---------------------------------------------------------------------
class KvCacheScorer(Scorer):
    name = "kvcache"

    def score(self, pods: Sequence[Pod], ctx: RequestCtx) -> list[float]:
        return [1.0 - p.kv_cache_util_pct / 100.0 for p in pods]


# ---------------------------------------------------------------------
# Queue: min-max normalised, inverted.
# ---------------------------------------------------------------------
class QueueScorer(Scorer):
    name = "queue"

    def score(self, pods: Sequence[Pod], ctx: RequestCtx) -> list[float]:
        if not pods:
            return []
        # Queue scorer моделирует «подсчёт активных запросов на поде»,
        # сигнал суммарной нагрузки.  В реальном EPP это
        # vllm:num_requests_waiting + vllm:num_requests_running
        # (через polling).  В синтетике используем `_true_running` —
        # моментальное число активных запросов (нет polling-задержки),
        # потому что EPP в реальном production-deployment настраивается
        # на минимальный refresh-interval (1 с и меньше) для
        # реактивности.  Чем больше running, тем дольше prefill_ready_t
        # для нового запроса.
        qs = [p._true_running for p in pods]
        qmin, qmax = min(qs), max(qs)
        if qmax == qmin:
            return [0.0] * len(pods)
        # Сглаженная min-max нормализация со слабым demper (+0.5):
        # при малой разнице max-min дифференциация сохраняется,
        # но не доминирует над KV/Prefix.
        rng = (qmax - qmin) + 0.5
        return [(qmax - q) / rng for q in qs]


# ---------------------------------------------------------------------
# Equal: r = c (default 1.0)
# ---------------------------------------------------------------------
class EqualScorer(Scorer):
    name = "equal"

    def __init__(self, value: float = 1.0) -> None:
        self.value = value

    def score(self, pods: Sequence[Pod], ctx: RequestCtx) -> list[float]:
        return [self.value] * len(pods)


# ---------------------------------------------------------------------
# Random: r ~ U[0, 1)
# ---------------------------------------------------------------------
class RandomScorer(Scorer):
    name = "random"

    def __init__(self, rng: np.random.Generator) -> None:
        self._rng = rng

    def score(self, pods: Sequence[Pod], ctx: RequestCtx) -> list[float]:
        return list(self._rng.random(len(pods)))


# ---------------------------------------------------------------------
# Prefix cache: r = L_match / N_total
# ---------------------------------------------------------------------
class PrefixCacheScorer(Scorer):
    name = "prefix"

    def __init__(self, index: PrefixIndex) -> None:
        self.index = index

    def score(self, pods: Sequence[Pod], ctx: RequestCtx) -> list[float]:
        total = len(ctx.prefix_hashes)
        if total == 0:
            return [0.0] * len(pods)
        matches = self.index.match_longest_prefix(ctx.prefix_hashes)
        return [matches.get(p.pod_id, 0) / total for p in pods]


# ---------------------------------------------------------------------
# Weighted aggregation
# ---------------------------------------------------------------------
def weighted_score(
    scorers_with_weights: Sequence[tuple[Scorer, float]],
    pods: Sequence[Pod],
    ctx: RequestCtx,
) -> list[float]:
    """Aggregate per-scorer outputs into one score per pod.

    .. math:: \\text{Score}(p_i) = \\sum_j \\text{clamp}(r_j(p_i), 0, 1) \\cdot w_j
    """
    if not pods:
        return []
    total = [0.0] * len(pods)
    for scorer, weight in scorers_with_weights:
        partial = scorer.score(pods, ctx)
        for i, s in enumerate(partial):
            total[i] += _clamp(s) * weight
    return total
