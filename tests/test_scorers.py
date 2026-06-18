"""Unit tests for routing_sim scorers.

Covers KvCacheScorer, QueueScorer, PrefixCacheScorer:
  - min-max normalisation correctness
  - tie-case behaviour (all equal → return 0.0)
  - epsilon-clamp in weighted_score
  - prefix-match fraction

Run: pytest tests/test_scorers.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from routing_sim.calibration import DEFAULT
from routing_sim.pod import Pod
from routing_sim.prefix_index import PrefixIndex
from routing_sim.scorers import (
    KvCacheScorer,
    QueueScorer,
    PrefixCacheScorer,
    RequestCtx,
    weighted_score,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_pods(*kv_utils: float) -> list[Pod]:
    pods = [Pod(pod_id=i, calib=DEFAULT) for i in range(len(kv_utils))]
    for pod, util in zip(pods, kv_utils):
        pod.kv_cache_util_pct = util
    return pods


def _set_running(pods: list[Pod], *counts: int) -> None:
    for pod, n in zip(pods, counts):
        pod._true_running = n


def _ctx(prompt_bytes: bytes = b"hello world", output_tokens: int = 16,
         prefix_hashes: list[int] | None = None) -> RequestCtx:
    return RequestCtx(
        request_id=0,
        prompt_bytes=prompt_bytes,
        output_tokens=output_tokens,
        prefix_hashes=prefix_hashes or [],
    )


# ---------------------------------------------------------------------------
# KvCacheScorer
# ---------------------------------------------------------------------------
class TestKvCacheScorer:
    def test_basic_formula(self):
        """score = 1 - G_i/100."""
        pods = _make_pods(0.0, 50.0, 100.0)
        scores = KvCacheScorer().score(pods, _ctx())
        assert scores == pytest.approx([1.0, 0.5, 0.0])

    def test_all_zero_util(self):
        """All pods idle → all scores = 1.0."""
        pods = _make_pods(0.0, 0.0, 0.0)
        scores = KvCacheScorer().score(pods, _ctx())
        assert scores == pytest.approx([1.0, 1.0, 1.0])

    def test_all_full(self):
        """All pods 100% → all scores = 0.0."""
        pods = _make_pods(100.0, 100.0)
        scores = KvCacheScorer().score(pods, _ctx())
        assert scores == pytest.approx([0.0, 0.0])

    def test_single_pod(self):
        pods = _make_pods(75.0)
        scores = KvCacheScorer().score(pods, _ctx())
        assert scores == pytest.approx([0.25])

    def test_empty_pods(self):
        assert KvCacheScorer().score([], _ctx()) == []


# ---------------------------------------------------------------------------
# QueueScorer
# ---------------------------------------------------------------------------
class TestQueueScorer:
    def test_tie_returns_zeros(self):
        """When all pods have the same running count → return 0.0 for all."""
        pods = _make_pods(0.0, 0.0, 0.0)
        _set_running(pods, 5, 5, 5)
        scores = QueueScorer().score(pods, _ctx())
        assert scores == pytest.approx([0.0, 0.0, 0.0])

    def test_one_idle_two_busy(self):
        """Pod 0 idle (running=0), pods 1/2 busy (running=10).
        Pod 0 should get the highest score; pods 1 and 2 equal lower score."""
        pods = _make_pods(0.0, 0.0, 0.0)
        _set_running(pods, 0, 10, 10)
        scores = QueueScorer().score(pods, _ctx())
        # pod 0: (10-0)/(10-0+0.5) = 10/10.5 ≈ 0.952
        # pod 1,2: (10-10)/(10-0+0.5) = 0/10.5 = 0
        assert scores[0] > scores[1]
        assert scores[1] == pytest.approx(scores[2])
        assert scores[0] == pytest.approx(10.0 / 10.5, abs=1e-6)

    def test_monotone_decreasing(self):
        """Higher running count → lower score (inverse relationship)."""
        pods = _make_pods(0.0, 0.0, 0.0, 0.0)
        _set_running(pods, 0, 3, 7, 12)
        scores = QueueScorer().score(pods, _ctx())
        assert scores[0] > scores[1] > scores[2] > scores[3]

    def test_scores_in_unit_interval(self):
        """Scores must be in [0, 1] for typical inputs."""
        pods = _make_pods(0.0, 0.0, 0.0)
        _set_running(pods, 1, 4, 9)
        scores = QueueScorer().score(pods, _ctx())
        for s in scores:
            assert 0.0 <= s <= 1.0

    def test_damper_prevents_full_one(self):
        """With damper +0.5, max score < 1.0 even when one pod is idle."""
        pods = _make_pods(0.0, 0.0)
        _set_running(pods, 0, 100)
        scores = QueueScorer().score(pods, _ctx())
        # max = (100-0)/(100-0+0.5) = 100/100.5 < 1.0
        assert scores[0] < 1.0
        assert scores[0] == pytest.approx(100.0 / 100.5, abs=1e-6)

    def test_empty_pods(self):
        assert QueueScorer().score([], _ctx()) == []


# ---------------------------------------------------------------------------
# PrefixCacheScorer
# ---------------------------------------------------------------------------
class TestPrefixCacheScorer:
    def test_no_prefix_hashes_zero_score(self):
        """Empty prefix_hashes → score 0 for all pods."""
        index = PrefixIndex(max_size=DEFAULT.prefix_lru_size)
        pods = _make_pods(0.0, 0.0)
        scorer = PrefixCacheScorer(index)
        scores = scorer.score(pods, _ctx(prefix_hashes=[]))
        assert scores == pytest.approx([0.0, 0.0])

    def test_full_prefix_match(self):
        """Pod that has seen all prefix blocks gets score 1.0."""
        index = PrefixIndex(max_size=DEFAULT.prefix_lru_size)
        pods = _make_pods(0.0, 0.0)
        hashes = [1, 2, 3, 4]
        # Register all hashes as seen by pod 0: add(hashes, pod_id)
        index.add(hashes, pod_id=0)
        scorer = PrefixCacheScorer(index)
        scores = scorer.score(pods, _ctx(prefix_hashes=hashes))
        assert scores[0] == pytest.approx(1.0)
        assert scores[1] == pytest.approx(0.0)

    def test_partial_prefix_match(self):
        """Pod with half the prefix blocks gets score ≈ 0.5."""
        index = PrefixIndex(max_size=DEFAULT.prefix_lru_size)
        pods = _make_pods(0.0, 0.0)
        hashes = [10, 20, 30, 40]
        # Pod 0 has first 2 blocks only
        index.add(hashes[:2], pod_id=0)
        scorer = PrefixCacheScorer(index)
        scores = scorer.score(pods, _ctx(prefix_hashes=hashes))
        # Longest prefix match from [10,20,30,40]: pod 0 matches up to idx 2 → 2/4 = 0.5
        assert scores[0] == pytest.approx(0.5)
        assert scores[1] == pytest.approx(0.0)

    def test_empty_pods(self):
        index = PrefixIndex(max_size=DEFAULT.prefix_lru_size)
        scorer = PrefixCacheScorer(index)
        assert scorer.score([], _ctx(prefix_hashes=[1, 2])) == []


# ---------------------------------------------------------------------------
# weighted_score + epsilon clamp
# ---------------------------------------------------------------------------
class TestWeightedScore:
    def test_clamp_above_one(self):
        """Scores above 1.0 from a scorer are clamped before weighting."""
        from routing_sim.scorers import EqualScorer, _clamp

        class OverflowScorer:
            name = "overflow"
            def score(self, pods, ctx):
                return [2.0] * len(pods)  # out-of-range

        pods = _make_pods(0.0)
        result = weighted_score([(OverflowScorer(), 1.0)], pods, _ctx())
        # 2.0 clamped to 1.0 × weight 1.0 = 1.0
        assert result == pytest.approx([1.0])

    def test_clamp_below_zero(self):
        """Scores below 0.0 are clamped to 0.0."""

        class NegativeScorer:
            name = "neg"
            def score(self, pods, ctx):
                return [-5.0] * len(pods)

        pods = _make_pods(0.0, 0.0)
        result = weighted_score([(NegativeScorer(), 3.0)], pods, _ctx())
        assert result == pytest.approx([0.0, 0.0])

    def test_weighted_sum_multiple_scorers(self):
        """Weighted sum combines multiple scorer outputs correctly."""
        pods = _make_pods(0.0, 100.0)  # KV: 1.0 and 0.0
        _set_running(pods, 0, 0)  # queue tie → both 0.0
        result = weighted_score(
            [(KvCacheScorer(), 2.0), (QueueScorer(), 1.0)],
            pods,
            _ctx(),
        )
        # KV: pod0=1.0×2 + 0.0=2.0, pod1=0.0×2 + 0.0=0.0
        assert result[0] == pytest.approx(2.0)
        assert result[1] == pytest.approx(0.0)

    def test_empty_scorers(self):
        pods = _make_pods(0.0, 0.0)
        result = weighted_score([], pods, _ctx())
        assert result == pytest.approx([0.0, 0.0])

    def test_empty_pods(self):
        assert weighted_score([(KvCacheScorer(), 1.0)], [], _ctx()) == []
