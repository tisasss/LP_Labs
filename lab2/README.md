# ЛР № 2 — Транспортные и сетевые модели: задача о назначениях (вариант 6)

Задача о назначениях 6 бригад → 6 объектов, минимум суммарного времени.
Решатель: **HiGHS** через `scipy.optimize.linprog(method="highs")`.
Визуализация графа: **NetworkX**.

## Установка

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Запуск (одна команда)

```bash
python src/run_all.py
```

При первом запуске данные автоматически сгенерируются с seed = 10027.

## Результаты

- `out/solution_base.csv`, `out/solution_greedy.csv` — матрицы назначений
- `out/network_base.png`, `out/network_no_edge.png`, `out/network_growth.png`, `out/network_greedy.png` — графы
- `out/scenarios_summary.csv` — сводка по сценариям
- `out/log_*.txt` — статусы и независимая проверка