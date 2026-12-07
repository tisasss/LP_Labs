"""MILP-модель задачи выбора проектов."""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import linprog, milp, LinearConstraint, Bounds

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"


def load_data():
    return (pd.read_csv(DATA / "projects.csv"),
            pd.read_csv(DATA / "dependencies.csv"),
            pd.read_csv(DATA / "suppliers.csv"))


def build_arrays(proj, deps, sup, budget, bigm_override=None):
    n, S = len(proj), len(sup)
    cost = proj["cost"].to_numpy(float)
    profit = proj["profit"].to_numpy(float)
    sup_of = proj["supplier"].to_numpy()
    sup_ids = sup["id"].tolist()
    sup_min = sup["min_batch"].to_numpy(float)
    idx = {pid: k for k, pid in enumerate(proj["id"])}

    c = np.concatenate([-profit, np.zeros(S)])  # min -profit

    BIG = np.array([cost[sup_of == s].sum() for s in sup_ids])
    if bigm_override is not None:
        BIG = np.full(S, bigm_override)

    rows, lb, ub = [], [], []

    # 1. Бюджет
    r = np.zeros(n + S); r[:n] = cost
    rows.append(r); lb.append(-np.inf); ub.append(budget)

    # 2. Зависимости
    for _, row in deps.iterrows():
        r = np.zeros(n + S)
        r[idx[row["if_project"]]] = 1.0
        r[idx[row["then_project"]]] -= 1.0
        rows.append(r); lb.append(-np.inf); ub.append(0.0)

    # 3. Активация
    for s_idx, s_id in enumerate(sup_ids):
        for i, sid in enumerate(sup_of):
            if sid == s_id:
                r = np.zeros(n + S); r[i] = 1.0; r[n + s_idx] = -1.0
                rows.append(r); lb.append(-np.inf); ub.append(0.0)

    # 4. Минимальная партия (низ)
    for s_idx, s_id in enumerate(sup_ids):
        r = np.zeros(n + S)
        for i, sid in enumerate(sup_of):
            if sid == s_id: r[i] = cost[i]
        r[n + s_idx] = -sup_min[s_idx]
        rows.append(r); lb.append(0.0); ub.append(np.inf)

    # 5. BIG-M (верх)  sum cost_i x_i - BIG_s y_s <= 0
    for s_idx, s_id in enumerate(sup_ids):
        r = np.zeros(n + S)
        for i, sid in enumerate(sup_of):
            if sid == s_id: r[i] = cost[i]
        r[n + s_idx] = -BIG[s_idx]
        rows.append(r); lb.append(-np.inf); ub.append(0.0)

    return (c, np.vstack(rows), np.array(lb), np.array(ub), n, S, BIG)


def to_ub_form(A, lb, ub):
    mask_u = np.isfinite(ub)
    mask_l = np.isfinite(lb)
    Au = [A[mask_u]] if mask_u.any() else []
    bu = [ub[mask_u]] if mask_u.any() else []
    if mask_l.any():
        Au.append(-A[mask_l]); bu.append(-lb[mask_l])
    return np.vstack(Au), np.concatenate(bu)


def solve_lp(c, A, lb, ub, n, S):
    A_ub, b_ub = to_ub_form(A, lb, ub)
    return linprog(c, A_ub=A_ub, b_ub=b_ub,
                   bounds=[(0, 1)] * (n + S), method="highs")


def solve_milp(c, A, lb, ub, n, S, time_limit=120):
    integrality = np.ones(n + S, dtype=int)  # все бинарные
    bounds = Bounds(lb=np.zeros(n + S), ub=np.ones(n + S))
    lc = LinearConstraint(A, lb=lb, ub=ub)
    return milp(c, constraints=lc, integrality=integrality, bounds=bounds,
                options={"time_limit": time_limit, "disp": False})