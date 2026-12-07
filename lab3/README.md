# ЛР № 3 — MILP-модель дискретного выбора (вариант 6)

Выбор проектов при капитальном бюджете с зависимостями (0/1 рюкзак+).
Решатель: **HiGHS MILP** через `scipy.optimize.milp`. LP-релаксация — `linprog(method="highs")`.

## Установка

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Запуск (одна команда)

```bash
python src/run_all.py
```

При первом запуске данные автоматически генерируются с seed = 10027.

## Результаты

- `out/solution_base.csv` — выбор проектов (LP-дроби vs MILP 0/1)
- `out/scenarios_summary.csv` — сводка по сценариям (base / deficit / stress / greedy / bigm)
- `out/scale_curve.csv` и `out/scale_curve.png` — кривая «время / gap» на задачах 10/20/40/80
- `out/log_*.txt` — статусы и независимая проверка