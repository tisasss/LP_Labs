"""Генерация данных ЛР2, вариант 6, seed=10027."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 10027
VARIANT = 6
BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"; DATA.mkdir(exist_ok=True)

rng = np.random.default_rng(SEED)

brigades = pd.DataFrame({
    "id":   ["B1", "B2", "B3", "B4", "B5", "B6"],
    "name": ["Электромонтажная", "Сантехническая", "Отделочная",
             "Универсальная-1", "Универсальная-2", "Универсальная-3"],
})

objects = pd.DataFrame({
    "id":   ["O1", "O2", "O3", "O4", "O5", "O6"],
    "name": ["ЖК Левобережный", "Офис Мира", "Школа №12",
             "ТЦ Северный", "Поликлиника №3", "Склад Запад"],
})

# Матрица времён (часы). Структура: специалисты + быстрые «универсалы»,
# которые конфликтуют со специалистами за объекты.
times = np.array([
    [ 4,  3, 15, 14, 13, 12],   # B1 — специалист по O1, O2
    [14, 15,  4,  3, 13, 12],   # B2 — специалист по O3, O4
    [13, 12, 15, 14,  4,  3],   # B3 — специалист по O5, O6
    [ 2,  2,  7,  8,  9, 10],   # B4 — быстрая бригада, топ на O1, O2
    [ 2,  2,  8,  9, 10,  7],   # B5 — быстрая бригада, топ на O1, O2
    [ 6,  5,  2,  7,  8,  9],   # B6 — быстрая бригада, топ на O3
], dtype=int)

times_df = pd.DataFrame(times, index=brigades["id"], columns=objects["id"])
times_df.index.name = "brigade"

brigades.to_csv(DATA / "brigades.csv", index=False)
objects.to_csv(DATA / "objects.csv", index=False)
times_df.to_csv(DATA / "times.csv")

meta = {
    "variant": VARIANT, "group": 507, "N": 27, "Q": 0, "Y": 26, "seed": SEED,
    "n_brigades": 6, "n_objects": 6,
    "description": "Задача о назначениях: 6 бригад → 6 объектов, минимум суммарного времени",
    "units": {"time": "часы", "supply_demand": "единиц (1 бригада на 1 объект)"},
}
(DATA / "meta.json").write_text(
    json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"OK, данные записаны в {DATA}")
print(times_df)