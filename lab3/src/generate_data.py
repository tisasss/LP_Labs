"""Данные ЛР3, вариант 6, seed=10027."""
import json
from pathlib import Path
import pandas as pd

SEED = 10027
VARIANT = 6
BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"; DATA.mkdir(exist_ok=True)

projects = pd.DataFrame({
    "id": ["IT1","IT2","IT3","IT4","Стр1","Стр2","Стр3","Стр4",
           "R&D1","R&D2","R&D3","Мрк1","Мрк2","Инф1","Инф2"],
    "name": ["Внедрение ERP","Сайт компании","Мобильное приложение","Дата-центр",
             "ЖК Левобережный","Офис Мира","Школа №12","ТЦ Северный",
             "R&D: AI-платформа","R&D: новые материалы","R&D: биотех",
             "Реклама в соцсетях","ТВ-кампания",
             "Модернизация склада","Логистический хаб"],
    "category": ["IT","IT","IT","IT","Строит","Строит","Строит","Строит",
                 "R&D","R&D","R&D","Марк","Марк","Инфра","Инфра"],
    "supplier": ["S2","S2","S2","S2","S1","S1","S1","S1",
                 "S2","S2","S2","S3","S3","S3","S3"],
    "cost":   [5, 4, 3, 6, 7, 6, 5, 8, 4, 3, 5, 2, 3, 4, 3],
    "profit": [8, 6, 5, 9, 12, 10, 8, 13, 9, 7, 11, 3, 4, 3, 2],
})

dependencies = pd.DataFrame({
    "if_project":  ["IT1", "IT3", "R&D1", "Стр1", "Мрк1"],
    "then_project":["IT2", "IT4", "IT1", "Инф1", "IT2"],
})

suppliers = pd.DataFrame({
    "id": ["S1", "S2", "S3"],
    "name": ["СтройТрест", "ТехноСофт", "МедиаГрупп"],
    "min_batch": [8, 10, 5],
})

BUDGET = 30.0

projects.to_csv(DATA / "projects.csv", index=False)
dependencies.to_csv(DATA / "dependencies.csv", index=False)
suppliers.to_csv(DATA / "suppliers.csv", index=False)

meta = {"variant": VARIANT, "group": 507, "N": 27, "Q": 0, "Y": 26,
        "seed": SEED, "n_projects": 15, "n_dependencies": 5,
        "n_suppliers": 3, "budget_mrub": BUDGET,
        "units": {"cost": "млн ₽", "profit": "млн ₽ (NPV)", "budget": "млн ₽"},
        "description": "Выбор проектов при капитальном бюджете с зависимостями (0/1 рюкзак+)"}
(DATA / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                encoding="utf-8")
print(f"OK, данные записаны в {DATA}")