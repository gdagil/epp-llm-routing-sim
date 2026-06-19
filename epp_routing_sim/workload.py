"""Workload generator: Poisson arrivals + lognormal prompt/output sizes.

The generator yields ``Request`` records lazily, so the simulator can
stream them through its event loop without materialising the whole
trace in memory.

Prompts are emitted as raw bytes; a "shared-prefix" request prepends
one of ``shared_prefix_pool_size`` deterministic byte templates.  This
mirrors the assumption that a small number of system prompts dominates
the prefix-reuse opportunity in real LLM deployments (RouteLLM Tab. 4,
SGLang RadixAttention Sec. 5.3).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .calibration import DEFAULT, Calibration


@dataclass
class Request:
    request_id: int
    arrival_t: float
    prompt_bytes: bytes
    prompt_tokens: int
    output_tokens: int
    is_shared_prefix: bool


class Workload:
    """Stationary Poisson workload with configurable shared-prefix mix."""

    def __init__(
        self,
        rate_rps: float,
        n_requests: int,
        seed: int = 42,
        shared_prefix_ratio: float = 0.0,
        calib: Calibration = DEFAULT,
    ) -> None:
        if rate_rps <= 0:
            raise ValueError("rate_rps must be positive")
        if not 0.0 <= shared_prefix_ratio <= 1.0:
            raise ValueError("shared_prefix_ratio must be in [0, 1]")
        self.rate_rps = rate_rps
        self.n_requests = n_requests
        self.shared_prefix_ratio = shared_prefix_ratio
        self.calib = calib
        self._rng = np.random.default_rng(seed)

        # Prebuild the shared-prefix pool deterministically.
        self._prefix_pool: list[bytes] = []
        prefix_bytes = calib.shared_prefix_blocks * calib.prefix_block_bytes
        for k in range(calib.shared_prefix_pool_size):
            seed_rng = np.random.default_rng(seed * 1000 + k)
            self._prefix_pool.append(bytes(seed_rng.integers(0, 256, size=prefix_bytes, dtype=np.uint8).tolist()))

    # ---- generation --------------------------------------------------
    def _sample_prompt_tokens(self) -> int:
        # Heavy-tail mixture (см. calibration.py `prompt_mixture`):
        # компоненты: короткие ~512 ток. (80%) и средние ~4096 ток. (20%).
        mixture = getattr(self.calib, "prompt_mixture", None)
        if mixture:
            weights = np.array([w for w, _, _ in mixture], dtype=float)
            weights = weights / weights.sum()
            idx = int(self._rng.choice(len(mixture), p=weights))
            _, median, sigma = mixture[idx]
            log_mean = float(np.log(median))
            x = self._rng.lognormal(log_mean, sigma)
        else:
            x = self._rng.lognormal(
                self.calib.prompt_len_log_mean,
                self.calib.prompt_len_log_sigma,
            )
        return int(np.clip(x, self.calib.prompt_len_min, self.calib.prompt_len_max))

    def _sample_output_tokens(self) -> int:
        # Медиана output из калибровки (по умолчанию 64 — типичный
        # chat-bot короткий ответ; см. calibration.py).
        log_mean = float(np.log(self.calib.output_len_log_median))
        x = self._rng.lognormal(log_mean, self.calib.output_len_log_sigma)
        return int(np.clip(x, self.calib.output_len_min, self.calib.output_len_max))

    def _make_prompt_bytes(self, prompt_tokens: int, is_shared: bool) -> bytes:
        # 1 token ≈ 4 bytes (rough but used consistently throughout).
        total_bytes = max(self.calib.prefix_block_bytes, prompt_tokens * 4)

        if is_shared:
            prefix = self._prefix_pool[int(self._rng.integers(0, len(self._prefix_pool)))]
            tail_len = max(0, total_bytes - len(prefix))
            tail = bytes(self._rng.integers(0, 256, size=tail_len, dtype=np.uint8).tolist())
            return prefix + tail
        return bytes(self._rng.integers(0, 256, size=total_bytes, dtype=np.uint8).tolist())

    def __iter__(self) -> Iterator[Request]:
        t = 0.0
        for rid in range(self.n_requests):
            # Poisson process: inter-arrival ~ Exp(rate).
            t += float(self._rng.exponential(1.0 / self.rate_rps))
            prompt_tokens = self._sample_prompt_tokens()
            output_tokens = self._sample_output_tokens()
            is_shared = bool(self._rng.random() < self.shared_prefix_ratio)
            prompt_bytes = self._make_prompt_bytes(prompt_tokens, is_shared)
            yield Request(
                request_id=rid,
                arrival_t=t,
                prompt_bytes=prompt_bytes,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                is_shared_prefix=is_shared,
            )
