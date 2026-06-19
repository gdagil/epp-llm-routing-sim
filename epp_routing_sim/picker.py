"""Max-Epsilon picker.

.. math::

    C_\\varepsilon = \\{ i : \\text{Score}(p_i) \\geq \\max_j \\text{Score}(p_j) - \\varepsilon \\}

Returns a uniformly random member of :math:`C_\\varepsilon`, matching
the reference Go implementation when the backoff picker is ``Random``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class MaxEpsilonPicker:
    def __init__(self, rng: np.random.Generator, epsilon: float = 0.10) -> None:
        if epsilon < 0:
            raise ValueError("epsilon must be non-negative")
        self.epsilon = epsilon
        self._rng = rng

    def pick(self, scores: Sequence[float]) -> int:
        if not scores:
            raise ValueError("no candidates to pick from")
        max_s = max(scores)
        threshold = max_s - self.epsilon
        candidates = [i for i, s in enumerate(scores) if s >= threshold]
        if len(candidates) == 1:
            return candidates[0]
        return int(self._rng.choice(candidates))


class RoundRobinPicker:
    """Baseline round-robin picker — ignores the score vector."""

    def __init__(self) -> None:
        self._next = 0

    def pick(self, scores: Sequence[float]) -> int:
        i = self._next % len(scores)
        self._next += 1
        return i
