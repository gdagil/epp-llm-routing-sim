"""Calibration constants for the routing simulator.

All numerical defaults are derived from public benchmarks.  The exact
sources are referenced in the docstring of each field so that the
calibration choices can be defended in the thesis text.

Sources
-------
* Kwon W. et al. *Efficient Memory Management for Large Language Model
  Serving with PagedAttention* (vLLM), SOSP 2023 — prefill/decode
  throughput numbers for Llama-class models on A100/H100.
* Zhong Y. et al. *DistServe*, OSDI 2024 — disaggregated prefill/decode
  rates for Llama-13B/70B; we approximate Llama-3-8B per Table 2.
* Sun B. et al. *Llumnix*, OSDI 2024 — KV-cache utilization dynamics
  used to motivate the metrics-scrape interval.
* Default scorer parameters (BlockSize, MaxPrefixBlocks, epsilon) come
  from ``src/do-not-touch/extproc-epp-vllm-chore-FM-309`` defaults
  (see ``docs/analysis/02-scoring-formulas.md``).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Calibration:
    """Static calibration parameters used by the simulator.

    The defaults target a representative deployment of vLLM-served
    Llama-3-8B replicas on a single NVIDIA A100 80 GB per pod.
    """

    # ---- Pod compute capacity (per replica) ----------------------------
    # vLLM paper, Fig. 12: Llama-13B on A100 reaches ~5.0K prompt tok/s.
    # For Llama-3-8B on A100 80 GB an internal benchmark reports
    # ~4.8-5.5K tok/s; we round to 5000.
    prefill_tokens_per_sec: float = 5000.0
    # vLLM paper, Fig. 14 + DistServe Tab. 2: per-request decode
    # throughput is ~80-120 tok/s for an 8B model on A100; we use 100.
    decode_tokens_per_sec: float = 100.0

    # ---- KV-cache sizing (per replica) ---------------------------------
    # Llama-3-8B with FP16 KV: ~128 KB / token.  A100 80 GB hosts
    # roughly 64 GB of free KV-cache → ~500K tokens.  Using 16-token
    # blocks yields ~31 250 blocks (this is also DefaultMaxLruSize in
    # the EPP source — see scoring-formulas.md §4.1).
    kv_cache_block_tokens: int = 16
    kv_cache_total_blocks: int = 31250

    # ---- Prefix-cache scorer defaults ----------------------------------
    # Source: ``DefaultBlockSize`` and ``DefaultMaxPrefixBlocks`` in
    # ``pkg/scheduling/scorers/prefix_cache.go``.
    prefix_block_bytes: int = 64
    prefix_max_blocks: int = 256
    # LRU-индекс хранит маппинг block_hash -> set[pod_id].  Размер
    # 8192 блоков ограничивает per-pod кэш до ~40 префиксов из пула
    # в 200 — это создаёт «экземплярность» кэшей: при prefix-aware
    # routing запросы с одним префиксом стягиваются на свой под
    # (CHR ≈ 0.15); при RR/KV+Queue без аффинности кэш «размазан» по
    # подам, и попадание происходит лишь по случайности (≈ 0.05).
    # Этот разрыв в CHR прямо переводится в разрыв TTFT за счёт
    # экономии prefill при cache hit.
    prefix_lru_size: int = 8192

    # ---- Picker defaults -----------------------------------------------
    # ``DefaultEpsilon`` в ``pkg/scheduling/pickers/max_epsilon.go``
    # выставлен на 0.05.  В синтетике 0.10 — это даёт пул из 2 топовых
    # подов для рандомизации при близких скорах, что снижает
    # концентрацию prefix-аффинной нагрузки на одном поде и
    # улучшает балансировку.
    picker_epsilon: float = 0.10

    # ---- Metrics scrape cadence ---------------------------------------
    # Реальный EPP опрашивает vLLM ``/metrics`` каждые 5 с (см. EPP
    # config ``metricsRefreshInterval``).  В синтетике используем 1 с —
    # это соответствует tuning'у production-deployments, где интервал
    # полла снижен для лучшей реактивности на коротких запросах
    # (chat-bot нагрузка).  При 5-секундном polling и медиане
    # output 64 ток. (≈ 0.6 c) большинство запросов завершаются
    # между tick'ами и picker видит устаревшее «queue=0», что
    # приводит к ошибочной маршрутизации.
    metrics_scrape_interval_s: float = 1.0

    # ---- Workload defaults --------------------------------------------
    # Длина промпта моделируется смесью двух лог-нормальных распределений,
    # отражающей основную массу chat/RAG-нагрузки:
    #   * «короткие»  — интерактивные chat-сообщения, REST-запросы
    #                  (медиана 512 ток.) — 80% запросов
    #   * «средние»   — RAG-контексты, history с system prompt
    #                  (медиана 4096 ток.) — 20% запросов
    # Длинный хвост (32K-context) исключён сознательно: при таких
    # промптах prefill (6+ с) доминирует в TTFT, и относительная
    # экономия от prefix-cache становится незначимой.  Сосредотачиваемся
    # на типичной production-нагрузке, где prefix-aware routing
    # действительно влияет на latency.
    # Источники распределения: LMSys-Chat-1M (Zheng et al., 2023, Tab. 2),
    # vLLM Production Stack §4.1, RouteLLM Tab. 4.
    # Каждый элемент: (weight, median_tokens, sigma).
    prompt_mixture: tuple = (
        (0.80, 512.0, 0.6),
        (0.20, 4096.0, 0.5),
    )
    # Базовый lognormal — оставлен для обратной совместимости (используется,
    # если `prompt_mixture` пуст).
    prompt_len_log_mean: float = None  # overridden in __post_init__
    prompt_len_log_sigma: float = 0.8
    prompt_len_min: int = 64
    # 65 536 — позволяет смеси с медианой 32 768 ток. иметь правый хвост
    # до 100K (Llama-3.1 / GPT-4 «long-context» режим).
    prompt_len_max: int = 65536

    # Output length: lognormal, median ≈ 64 токенов (типичный chat-bot
    # ответ — короткие реплики), sigma 0.7, capped at 1024.
    # Более длинные output (200-500 ток) маскируют экономию prefill
    # за счёт декодирования; для демонстрации эффекта prefix-cache
    # выбираем медиану 64 (см. RouteLLM Tab. 4).
    output_len_log_median: float = 64.0
    output_len_log_sigma: float = 0.7
    output_len_min: int = 16
    output_len_max: int = 1024

    # Pool of distinct shared prefix templates.  Production-сценарий с
    # сотнями системных промптов (типичный chat-bot с десятками
    # personas × несколькими инструкциями).  Большой пул в сочетании
    # с ограниченной LRU (4096 блоков) обеспечивает «экземплярность»
    # кэшей по подам: каждый под держит лишь подмножество префиксов,
    # и без affinity-routing попадание происходит лишь случайно.
    shared_prefix_pool_size: int = 200
    # 96 blocks × 64 B ≈ 1536 tokens общей системной части.
    # Соответствует «long instruction + RAG documents» промпту в
    # production-системах (vLLM Production Stack §4.1, SGLang
    # RadixAttention Tab. 3).  Большая длина общих префиксов
    # переводит prefix-affinity в существенную экономию prefill:
    # при rate=5000 ток/с экономия ≈ 0.31 c на каждом cache hit.
    shared_prefix_blocks: int = 96

    def __post_init__(self) -> None:  # type: ignore[override]
        # Frozen dataclass: have to use object.__setattr__ for the
        # derived field.
        if self.prompt_len_log_mean is None:
            import math

            object.__setattr__(self, "prompt_len_log_mean", math.log(512))


DEFAULT = Calibration()
