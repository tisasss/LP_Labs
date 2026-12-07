"""LP-модель задачи о назначениях."""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import linprog

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"


def load_data():
    br = pd.read_csv(DATA / "brigades.csv")
    ob = pd.read_csv(DATA / "objects.csv")
    tm = pd.read_csv(DATA / "times.csv", index_col=0)
    return br, ob, tm


def build_model(times, supply, demand, max_cap=None, forbidden=None):
    """times (n,m), supply (n,), demand (m,).
       max_cap: если None — без верхней границы; иначе cap на x_ij.
       forbidden: множество пар (i,j), запрещённых в модели."""
    n, m = times.shape
    if max_cap is None:
        max_cap = float("inf")
    forbidden = set(forbidden or [])

    nv = n * m
    def ix(i, j): return i * m + j

    c = times.flatten().astype(float)

    A_eq = np.zeros((n + m, nv))
    for i in range(n):
        for j in range(m):
            A_eq[i, ix(i, j)] = 1.0
    for j in range(m):
        for i in range(n):
            A_eq[n + j, ix(i, j)] = 1.0
    b_eq = np.concatenate([supply, demand])

    bounds = [(0.0, 0.0 if (i, j) in forbidden else max_cap)
              for i in range(n) for j in range(m)]

    meta = dict(n=n, m=m, supply=supply, demand=demand,
                times=times, forbidden=forbidden)
    return c, A_eq, b_eq, None, None, bounds, meta


def solve(c, A_eq, b_eq, A_ub, b_ub, bounds):
    return linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                   bounds=bounds, method="highs")