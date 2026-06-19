# epp-llm-routing-sim

**Дискретно-событийный симулятор адаптивной маршрутизации запросов в распределённых системах инференса больших языковых моделей (БЯМ).**

Воспроизводимый стенд для количественной оценки контекстно-зависимого ранжирования вычислительных узлов: KV-aware, load-aware (queue) и prefix-cache скоринг с пикером Max-Epsilon. Модель воспроизводит поведение EPP-роутера (Envoy External Processing) над кластером из нескольких реплик vLLM и сравнивает «умные» политики с базовым Round Robin.

Стенд сопровождает магистерскую диссертацию «Разработка системы адаптивной маршрутизации запросов с использованием контекстно-зависимого ранжирования вычислительных узлов в распределённых системах инференса больших языковых моделей» (МАИ, 2026).

[![CI](https://github.com/gdagil/epp-llm-routing-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/gdagil/epp-llm-routing-sim/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://gdagil.github.io/epp-llm-routing-sim/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

📖 **Документация (теория, формулы, API):** <https://gdagil.github.io/epp-llm-routing-sim/>

### Балансировка в действии

Слева — Round Robin вслепую шлёт запросы на перегруженный под 0; справа — полная модель скоринга распознаёт «горячий» под по метрикам и выравнивает нагрузку (анимация реального прогона, под 0 — золотой):

![Балансировка нагрузки во времени](results/figures/balancing.gif)

---

## Ключевые результаты

Полная модель скоринга **KV+Queue+Prefix** против **Round Robin**, 4 пода, нагрузка λ = 13 запросов/с (~75 % пропускной способности), усреднение по 8 независимым seed (42…49), 95 % доверительные интервалы Стьюдента:

| Метрика | Round Robin | KV+Queue | KV+Queue+Prefix | Δ Full/RR |
|---|---|---|---|---|
| Среднее TTFT, с (равномерн.) | 2.449 ± 0.638 | 1.537 ± 0.214 | 1.330 ± 0.165 | **−45.7 %** |
| Среднее TTFT, с (перекос) | 2.471 ± 0.637 | 1.630 ± 0.254 | 1.419 ± 0.174 | **−42.6 %** |
| TTFT p95, с (равномерн.) | 7.929 ± 3.460 | 4.332 ± 0.573 | 3.782 ± 0.579 | **−52.3 %** |
| CHR (равномерн.) | 0.017 ± 0.002 | 0.016 ± 0.003 | 0.049 ± 0.004 | **+190.5 %** |
| Дисперсия нагрузки (перекос) | 62.28 ± 63.54 | 0.87 ± 0.15 | 0.94 ± 0.07 | **−98.5 %** |
| Эфф. RPS @ SLO 10 с (перекос) | 11.48 ± 1.00 | 12.46 ± 0.32 | 12.46 ± 0.30 | **+8.6 %** |

> Таблица генерируется автоматически (`results/summary.md`). TTFT — Time To First Token, CHR — Cache Hit Rate (доля токенов промпта, найденных в prefix-кэше пода).

**TTFT при росте нагрузки** — чем выше λ, тем больше разрыв между Round Robin и адаптивными политиками:

![TTFT vs нагрузка](results/figures/fig-latency-rps.png)

**Эффект prefix-cache routing** — CHR растёт с долей общих префиксов, TTFT падает (mean ± 95 % ДИ по 8 seed):

![CHR и TTFT vs доля префиксов](results/figures/fig-chr.png)

---

## Быстрый старт

```bash
pip install -e ".[dev,docs]"       # установка пакета + инструментов
python -m epp_routing_sim           # все сценарии + фигуры + сводка → results/
```

Точка входа доступна тремя способами: `python -m epp_routing_sim`, консольная
команда `epp-routing-sim` (после установки) и `python run.py`.

Или через `make`:

```bash
make setup      # pip install -e ".[dev,docs]"
make run        # полный прогон (≈ 1–2 мин)
make scenarios  # только CSV сценариев S1–S4 (быстро)
make figures    # только фигуры + multi-seed CI
make test       # юнит-тесты скореров (20 шт.)
make lint       # ruff
make docs       # собрать сайт документации
```

Прогон **детерминирован**: при одном и том же конфиге и seed результаты бит-в-бит совпадают. CSV-замеры попадают в `results/`, графики PNG — в `results/figures/`.

---

## Конфигурация

Все параметры вынесены в один YAML-файл — [`configs/config.yaml`](configs/config.yaml). Чтобы изменить эксперимент, правьте конфиг и перезапускайте `python -m epp_routing_sim` (или `--config my.yaml`). Никаких «магических чисел» в коде нет. Полный справочник параметров — в [документации](https://gdagil.github.io/epp-llm-routing-sim/configuration/).

Три блока:

* **`calibration`** — физическая модель пода и нагрузки: скорости prefill/decode, ёмкость KV-кэша, размер LRU-индекса префиксов, ε пикера, интервал опроса метрик, бимодальная смесь длин промптов, длина ответа, пул общих префиксов. Значения откалиброваны по публичным бенчмаркам (vLLM SOSP'23, DistServe OSDI'24, Llumnix, LMSYS-Chat-1M) — ссылки в комментариях конфига.
* **`experiment`** — seed(ы), число подов, веса скореров, форма «горячего» пода, SLO.
* **`scenarios` / `figures`** — параметры четырёх сценариев и пяти фигур (λ, число запросов, доли префиксов и т. п.).

Пример — поменять веса скореров и число подов:

```yaml
experiment:
  n_pods: 8
  weights: {kvcache: 1.0, queue: 2.0, prefix: 4.0}
```

---

## Модель

Дискретно-событийная симуляция (Discrete Event Simulation). В каждый момент модельного времени обрабатывается очередь событий: прибытие запроса (пуассоновский поток λ) → назначение пода роутером → prefill (с учётом cache hit) → decode → завершение (фиксируется TTFT и полное время).

| Компонент | Файл | Назначение |
|---|---|---|
| `Pod` | `epp_routing_sim/pod.py` | реплика vLLM: KV-кэш, очередь, prefill/decode, метрики |
| `Workload` | `epp_routing_sim/workload.py` | генератор нагрузки: бимодальная смесь длин, общие префиксы |
| `KvCacheScorer` | `epp_routing_sim/scorers.py` | скор по заполненности KV-кэша GPU |
| `QueueScorer` | `epp_routing_sim/scorers.py` | скор по числу выполняемых запросов (load-aware) |
| `PrefixCacheScorer` | `epp_routing_sim/scorers.py` | скор по доле префикса в LRU-индексе пода |
| `MaxEpsilonPicker` | `epp_routing_sim/picker.py` | выбор пода: argmax с ε-рандомизацией |
| `PrefixIndex` | `epp_routing_sim/prefix_index.py` | цепочечный xxhash64 + LRU `block_hash → set[pod]` |
| `Simulator` | `epp_routing_sim/simulator.py` | событийный цикл |
| `Metrics` | `epp_routing_sim/metrics.py` | TTFT, TPOT, CHR, Load Variance, SLO-attainment |

Итоговый скор узла — взвешенная сумма нормализованных оценок с насыщением:

```
Score(pod) = Σ_j  clamp(r_j(pod), 0, 1) · w_j
```

Веса по умолчанию: `kvcache = 0.5`, `queue = 2.5`, `prefix = 3.0`.

---

## Сценарии

| Сценарий | Что проверяет | CSV |
|---|---|---|
| **S1** uniform vs skewed | базовая эффективность load-aware при равномерном и перекошенном («горячий под») старте | `s1_uniform_vs_skewed.csv` |
| **S2** prefix sweep | зависимость CHR и TTFT от доли общих префиксов α ∈ [0; 0.9] | `s2_shared_prefix.csv` |
| **S3** short vs long | чувствительность prefix-аффинности к длине промпта (256 vs 4096 ток.) | `s3_short_vs_long.csv` |
| **S4** baseline RR | чистый Round Robin как эталон | `s4_baseline_rr.csv` |

Замеры по хвостовым перцентилям (S2, α = 0.7, λ = 13):

| Перцентиль | Round Robin | KV+Queue | KV+Queue+Prefix |
|---|---|---|---|
| p50, с | 1.78 | 1.13 | 0.89 |
| p95, с | 7.95 | 4.69 | 3.52 |
| p99, с | 12.42 | 6.15 | 5.72 |

---

## Графики

Все фигуры генерируются `python run.py` в `results/figures/`.

| Фигура | Содержание |
|---|---|
| `fig-latency-rps.png` | среднее TTFT(λ) для трёх политик |
| `fig-chr.png` | CHR и TTFT vs доля префиксов (8 seed, 95 % ДИ) |
| `fig-tail-latency.png` | перцентили p50/p95/p99 TTFT |
| `fig-load-distribution.png` | распределение запросов по подам при «горячем» поде 0 |
| `fig-prompt-distribution.png` | гистограмма длин промптов (бимодальная смесь) |
| `balancing.gif` | анимация балансировки во времени (RR vs Full) |

**Балансировка при «горячем» поде** — Round Robin шлёт по 2000 запросов на каждый под (включая перегруженный pod 0), полная модель перераспределяет нагрузку:

![Распределение по подам](results/figures/fig-load-distribution.png)

**Хвостовая латентность:**

![Перцентили TTFT](results/figures/fig-tail-latency.png)

**Распределение длин промптов** (бимодальная смесь: 80 % короткие ~512 ток., 20 % средние ~4096 ток.):

![Распределение длин промптов](results/figures/fig-prompt-distribution.png)

---

## Воспроизводимость

* Все ГСЧ инициализируются seed из конфига (`numpy.random.default_rng(seed)`); базовый seed = 42.
* Multi-seed оценка идёт по 8 последовательным seed (42…49); 95 % ДИ — t-распределение Стьюдента (df = 7).
* Прогон идемпотентен: повторный `python run.py` даёт идентичные CSV и PNG.
* Юнит-тесты (`pytest tests/`) фиксируют корректность нормализации скореров, обработку tie-case и ε-clamp.

---

## Структура репозитория

```
epp-llm-routing-sim/
├── pyproject.toml           # пакетирование (PEP 621), entry point, ruff/pytest
├── configs/config.yaml      # ← все параметры (калибровка + сценарии + фигуры)
├── epp_routing_sim/         # пакет (импортируемый)
│   ├── cli.py · __main__.py #   точка входа (epp-routing-sim / python -m ...)
│   ├── config.py            #   загрузка YAML → Calibration + experiment
│   ├── calibration.py       #   физические константы пода/нагрузки
│   ├── pod.py · simulator.py · workload.py
│   ├── scorers.py · picker.py · prefix_index.py · metrics.py
│   ├── harness.py           #   run_one — один прогон эксперимента
│   ├── scenarios.py         #   S1–S4 (управляются конфигом)
│   ├── plots.py             #   фигуры + multi-seed CI + сводка
│   └── animate.py           #   GIF балансировки
├── docs/                    # документация MkDocs (теория, формулы, API)
├── tests/test_scorers.py    # юнит-тесты (20 шт.)
├── results/                 # CSV-замеры + figures/*.png + summary.md
├── .github/workflows/       # CI (тесты+lint) и деплой docs в GitHub Pages
├── run.py · Makefile · CHANGELOG.md · CONTRIBUTING.md · LICENSE
```

## Документация

Полная документация — на **[GitHub Pages](https://gdagil.github.io/epp-llm-routing-sim/)**:
[постановка задачи и теория](https://gdagil.github.io/epp-llm-routing-sim/theory/),
[скореры и пикер с выводом формул](https://gdagil.github.io/epp-llm-routing-sim/scorers/),
[модель стенда](https://gdagil.github.io/epp-llm-routing-sim/model/),
[справочник API](https://gdagil.github.io/epp-llm-routing-sim/api/).
Локальный предпросмотр: `make docs-serve`.

---

## Оговорки

Результаты получены на **программной модели**, а не на натурном оборудовании. Симулятор намеренно упрощает ряд факторов реальной системы (нестабильность GPU, сетевые задержки, paged eviction; см. §4.7 диссертации).

Предложенная маршрутизация **инвариантна относительно конкретной языковой модели**: она опирается на стандартные метрики движка инференса (`/metrics`) и структуру промпта, а не на внутреннее устройство модели. Поэтому **абсолютные** значения метрик (TTFT, CHR) зависят от развёрнутой модели и аппаратной конфигурации и в реальном развёртывании будут отличаться от стендовых, тогда как **относительные** улучшения и качественные тенденции переносятся. Стенд даёт устойчивые качественные выводы, а конкретные числа подлежат уточнению для каждой целевой модели и кластера.

---

## Лицензия

[MIT](LICENSE) © 2026 Danila Gudynin
