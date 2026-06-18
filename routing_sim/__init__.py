"""Routing simulator package.

Discrete-event simulation framework for evaluating context-aware LLM
inference routing strategies (KV-Cache, Queue, Prefix-Cache scorers and
Max-Epsilon picker), implemented per Chapter 2 of the thesis and the
formulas extracted in ``docs/analysis/02-scoring-formulas.md``.
"""

from .calibration import Calibration
from .pod import Pod
from .picker import MaxEpsilonPicker
from .prefix_index import PrefixIndex, hash_prompt
from .scorers import (
    EqualScorer,
    KvCacheScorer,
    PrefixCacheScorer,
    QueueScorer,
    RandomScorer,
    Scorer,
    weighted_score,
)
from .simulator import Simulator
from .workload import Workload, Request

__all__ = [
    "Calibration",
    "Pod",
    "MaxEpsilonPicker",
    "PrefixIndex",
    "hash_prompt",
    "EqualScorer",
    "KvCacheScorer",
    "PrefixCacheScorer",
    "QueueScorer",
    "RandomScorer",
    "Scorer",
    "weighted_score",
    "Simulator",
    "Workload",
    "Request",
]
