"""Metric collection for one simulator run."""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean
from typing import Optional

import numpy as np


@dataclass
class RequestRecord:
    request_id: int
    pod_id: int
    arrival_t: float
    prefill_done_t: float
    finish_t: float
    prompt_tokens: int
    output_tokens: int
    matched_prefix_tokens: int

    @property
    def ttft(self) -> float:
        return self.prefill_done_t - self.arrival_t

    @property
    def tpot(self) -> float:
        if self.output_tokens <= 1:
            return 0.0
        return (self.finish_t - self.prefill_done_t) / max(1, self.output_tokens - 1)


@dataclass
class MetricsCollector:
    n_pods: int
    requests: list[RequestRecord] = field(default_factory=list)
    per_pod_count: list[int] = field(default_factory=list)
    queue_samples: list[list[int]] = field(default_factory=list)  # one row per scrape
    sample_times: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.per_pod_count:
            self.per_pod_count = [0] * self.n_pods

    # ---- mutators ----------------------------------------------------
    def add_request(self, rec: RequestRecord) -> None:
        self.requests.append(rec)
        self.per_pod_count[rec.pod_id] += 1

    def sample_queue(self, t: float, queues: list[int]) -> None:
        self.sample_times.append(t)
        self.queue_samples.append(list(queues))

    # ---- summaries ---------------------------------------------------
    def summary(self, ttft_slo_s: float = 1.0) -> dict[str, float]:
        if not self.requests:
            return {
                "n_requests": 0,
                "ttft_mean": float("nan"),
                "ttft_p50": float("nan"),
                "ttft_p95": float("nan"),
                "ttft_p99": float("nan"),
                "tpot_mean": float("nan"),
                "throughput_rps": 0.0,
                "cache_hit_rate": 0.0,
                "load_variance_mean": 0.0,
                "slo_attainment": 0.0,
                "sustained_rps_slo": 0.0,
                "slo_attainment_10s": 0.0,
                "sustained_rps_slo_10s": 0.0,
                "prompt_len_p50": float("nan"),
                "prompt_len_p95": float("nan"),
                "prompt_len_p99": float("nan"),
            }
        ttfts = np.array([r.ttft for r in self.requests])
        tpots = np.array([r.tpot for r in self.requests])
        prompts = np.array([r.prompt_tokens for r in self.requests])
        total_match = sum(r.matched_prefix_tokens for r in self.requests)
        total_prompt = sum(r.prompt_tokens for r in self.requests)
        wall = max(r.finish_t for r in self.requests) - min(r.arrival_t for r in self.requests)
        rps = len(self.requests) / wall if wall > 0 else 0.0
        if self.queue_samples:
            variances = [float(np.var(row)) for row in self.queue_samples]
            load_var = float(mean(variances))
        else:
            load_var = 0.0
        # Sustained RPS under SLO: доля запросов с TTFT <= SLO
        # умноженная на эффективную RPS.  Это «эффективный throughput»,
        # который на самом деле обслуживается в SLO.
        # Считаем для двух уровней SLO:
        #   ttft_slo_s — жёсткий критерий (chat-bot интерактив, по умолчанию 1 с)
        #   10 с       — production-уровень для chat/RAG-сервисов с heavy-tail
        #                промптами; различает политики при bimodal mixture
        #                (mean TTFT RR ≈ 2,6 с, full ≈ 1,5 с при λ=13).
        slo_hits_strict = int(np.sum(ttfts <= ttft_slo_s))
        slo_attainment = slo_hits_strict / len(self.requests)
        sustained_rps_slo = slo_attainment * rps
        slo_hits_10s = int(np.sum(ttfts <= 10.0))
        slo_attainment_10s = slo_hits_10s / len(self.requests)
        sustained_rps_slo_10s = slo_attainment_10s * rps
        return {
            "n_requests": float(len(self.requests)),
            "ttft_mean": float(ttfts.mean()),
            "ttft_p50": float(np.percentile(ttfts, 50)),
            "ttft_p95": float(np.percentile(ttfts, 95)),
            "ttft_p99": float(np.percentile(ttfts, 99)),
            "tpot_mean": float(tpots.mean()),
            "throughput_rps": float(rps),
            "cache_hit_rate": (total_match / total_prompt) if total_prompt else 0.0,
            "load_variance_mean": load_var,
            "slo_attainment": float(slo_attainment),
            "sustained_rps_slo": float(sustained_rps_slo),
            "slo_attainment_10s": float(slo_attainment_10s),
            "sustained_rps_slo_10s": float(sustained_rps_slo_10s),
            "prompt_len_p50": float(np.percentile(prompts, 50)),
            "prompt_len_p95": float(np.percentile(prompts, 95)),
            "prompt_len_p99": float(np.percentile(prompts, 99)),
        }
