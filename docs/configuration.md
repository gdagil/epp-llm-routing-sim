# Конфигурация

Все параметры эксперимента вынесены в один файл —
[`configs/config.yaml`](https://github.com/gdagil/epp-llm-routing-sim/blob/main/configs/config.yaml).
Чтобы изменить эксперимент, правьте конфиг и перезапускайте `python -m epp_routing_sim`.
В коде **нет** «магических чисел».

Конфиг состоит из четырёх блоков.

## `calibration`

Физическая модель пода и нагрузки (см. [Модель стенда](model.md#калибровка)).
Поля соответствуют датаклассу `Calibration`; неизвестные ключи игнорируются,
пропущенные берутся из значений по умолчанию.

```yaml
calibration:
  prefill_tokens_per_sec: 5000.0
  decode_tokens_per_sec: 100.0
  kv_cache_total_blocks: 31250
  prefix_lru_size: 8192
  picker_epsilon: 0.10
  metrics_scrape_interval_s: 1.0
  prompt_mixture:                # [вес, медиана_токенов, sigma]
    - [0.80, 512.0, 0.6]
    - [0.20, 4096.0, 0.5]
  shared_prefix_blocks: 96
```

## `experiment`

Seed(ы), число подов, веса скореров, форма «горячего» пода, SLO.

```yaml
experiment:
  seed: 42
  seeds: [42, 43, 44, 45, 46, 47, 48, 49]   # для multi-seed + 95% ДИ
  n_pods: 4
  weights: {kvcache: 0.5, queue: 2.5, prefix: 3.0}
  phantom: {prompt_tokens: 1024, output_tokens: 256, finish_step_s: 2.0, prefill_backlog_s: 2.0}
  slo_seconds: 10.0
```

## `scenarios`

Параметры сценариев S1–S4 (см. [Сценарии](scenarios.md)). Пример:

```yaml
scenarios:
  s1_uniform_vs_skewed:
    n_requests: 1500
    rate_rps: 13.0
    skew_queue: 12
    shared_prefix_ratio: 0.5
    policies: [rr, kv_queue, full]
```

## `figures`

Параметры пяти графиков (диапазон $\lambda$, число запросов, доли префиксов).

```yaml
figures:
  latency_rps:
    rates: [5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0, 19.0]
    n_requests: 800
    shared_prefix_ratio: 0.7
    policies: [rr, kv_queue, full]
```

## Примеры правок

=== "Больше подов и другие веса"

    ```yaml
    experiment:
      n_pods: 8
      weights: {kvcache: 1.0, queue: 2.0, prefix: 4.0}
    ```

=== "Усилить нагрузку в S1"

    ```yaml
    scenarios:
      s1_uniform_vs_skewed:
        rate_rps: 17.0      # ближе к насыщению
        n_requests: 3000
    ```

Загрузка конфига в коде:

```python
from epp_routing_sim.config import load_config
cfg = load_config("configs/config.yaml")   # или None — поиск вверх от CWD
print(cfg.calibration.prefill_tokens_per_sec, cfg.experiment["n_pods"])
```
