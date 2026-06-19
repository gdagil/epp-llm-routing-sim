# Установка и запуск

## Требования

- Python ≥ 3.10
- зависимости (numpy, pandas, matplotlib, scipy, xxhash, pyyaml, pillow)
  ставятся автоматически.

## Установка

=== "Клонирование + editable"

    ```bash
    git clone https://github.com/gdagil/epp-llm-routing-sim.git
    cd epp-llm-routing-sim
    pip install -e ".[dev,docs]"
    ```

=== "Только запуск"

    ```bash
    pip install -e .          # без dev/docs-инструментов
    ```

## Воспроизведение

Один вызов пересобирает все CSV-замеры, графики PNG, анимацию и сводную таблицу в
`results/`:

```bash
python -m epp_routing_sim            # или: epp-routing-sim, или: python run.py
```

Прогон **детерминирован**: одинаковый конфиг + seed дают бит-в-бит идентичные CSV
(≈ 1–2 мин на полный прогон).

## Цели Make

| Команда | Действие |
|---|---|
| `make setup` | установка пакета с dev/docs-экстрами |
| `make run` | полный прогон (сценарии + графики + сводка) |
| `make scenarios` | только CSV сценариев S1–S4 (быстро) |
| `make figures` | только графики + multi-seed CI |
| `make gif` | пересобрать анимацию балансировки |
| `make test` | юнит-тесты скореров (20 шт.) |
| `make lint` | проверка ruff |
| `make docs` | собрать сайт документации в `./site` |
| `make docs-serve` | live-превью документации |

## Выбор конфига

По умолчанию используется `configs/config.yaml` (ищется вверх от текущего каталога).
Любой альтернативный конфиг:

```bash
python -m epp_routing_sim --config my_experiment.yaml
python -m epp_routing_sim --only scenarios     # scenarios | figures | all
```

Параметры подробно описаны на странице [Конфигурация](configuration.md).

## Локальная сборка документации

```bash
pip install -e ".[docs]"
mkdocs serve        # http://127.0.0.1:8000
mkdocs build --strict
```
