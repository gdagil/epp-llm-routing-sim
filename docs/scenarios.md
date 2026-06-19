# Сценарии и метрики

## Сравниваемые политики

| Политика | Скореры | Назначение |
|---|---|---|
| **Round Robin (RR)** | — | базовый циклический обход (baseline) |
| **KV+Queue** | KV-aware + load-aware | балансировка без учёта префиксов |
| **Full** | KV + Queue + Prefix | полная контекстно-зависимая модель |

Веса по умолчанию: $w_{\text{kv}} = 0{,}5$, $w_{\text{queue}} = 2{,}5$,
$w_{\text{prefix}} = 3{,}0$.

## Сценарии

| Сценарий | Что проверяет | Параметры | CSV |
|---|---|---|---|
| **S1** uniform vs skewed | базовая эффективность load-aware при равном и перекошенном старте | 4 пода, $\lambda{=}13$, 1500 запр., доля префиксов 0,5 | `s1_uniform_vs_skewed.csv` |
| **S2** prefix sweep | CHR и TTFT vs доля общих префиксов $\alpha \in [0; 0{,}9]$ | 1200 запр., $\lambda{=}13$ | `s2_shared_prefix.csv` |
| **S3** short vs long | чувствительность prefix-аффинности к длине промпта | 256 ток. при $\lambda{=}55$; 4096 ток. при $\lambda{=}3$ | `s3_short_vs_long.csv` |
| **S4** baseline RR | чистый Round Robin как эталон нормировки | 1500 запр., $\lambda{=}13$ | `s4_baseline_rr.csv` |

В режиме **skewed** под 0 стартует с 12 фантомными запросами в обработке
(«горячий» под) — роутер должен распознать перегрузку по метрикам и обойти его.

## Метрики качества

!!! info "TTFT (Time To First Token)"
    $$\mathrm{TTFT} = t_{\text{first\_token}} - t_{\text{arrival}}.$$
    Ключевая метрика latency; определяется задержкой prefill. Снижается
    KV-aware и prefix-cache маршрутизацией.

!!! info "TPOT (Time Per Output Token)"
    $$\mathrm{TPOT} = \frac{t_{\text{last\_token}} - t_{\text{first\_token}}}{N_{\text{out}}}.$$
    Пропускная способность decode-фазы. Снижается load-aware маршрутизацией.

!!! info "CHR (Cache Hit Rate)"
    $$\mathrm{CHR} = \frac{\sum_{r} L_{\text{match}}(p^{*}(r))}{\sum_{r} N_{\text{total}}(r)}.$$
    Доля токенов промпта, не требующих повторного prefill. Напрямую
    максимизируется Prefix Cache Scorer.

!!! info "Load Variance"
    $$\sigma^2_{\text{load}} = \frac{1}{n}\sum_i (L_i - \bar{L})^2.$$
    Равномерность распределения running-запросов. Минимизируется Queue Scorer.

!!! info "Sustained RPS @ SLO"
    Эффективный throughput при $\lambda = 13$ с учётом SLO:
    $\text{attainment}(\text{TTFT} \le 10\,\text{с}) \times \text{throughput}$.

## Связь метрик с алгоритмами

| Скорер | Целевая метрика |
|---|---|
| KV-Cache Scorer | снижение TTFT (меньше eviction) |
| Queue Scorer | снижение $\sigma^2_{\text{load}}$ и TPOT |
| Prefix Cache Scorer | рост CHR → снижение TTFT |

Аддитивная природа скора означает, что каждый компонент вносит **независимый**
вклад — это подтверждается тем, что KV+Queue устраняет неравномерность нагрузки,
но не извлекает выгоды из prefix-кэша, тогда как Full добавляет к этому ещё и рост
CHR. Численные результаты — на странице [Результаты](results.md).
