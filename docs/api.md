# Справочник API

Автодокументация ключевых модулей пакета `epp_routing_sim` (генерируется из
docstring'ов через [mkdocstrings](https://mkdocstrings.github.io/)).

## Конфигурация

::: epp_routing_sim.config
    options:
      members: [Config, load_config]

::: epp_routing_sim.calibration
    options:
      members: [Calibration]

## Скореры и пикер

::: epp_routing_sim.scorers
    options:
      heading_level: 3

::: epp_routing_sim.picker
    options:
      heading_level: 3

## Движок

::: epp_routing_sim.harness
    options:
      members: [run_one, make_policy]
      heading_level: 3

::: epp_routing_sim.simulator
    options:
      members: [Simulator]
      heading_level: 3

::: epp_routing_sim.metrics
    options:
      members: [MetricsCollector, RequestRecord]
      heading_level: 3
