"""Жадная эвристика: назначаем по парам в порядке возрастания времени."""
import numpy as np


def greedy_solve(times, supply, demand, forbidden=None):
    n, m = times.shape
    forbidden = set(forbidden or [])
    X = np.zeros((n, m))
    rem_s = supply.astype(float).copy()
    rem_d = demand.astype(float).copy()

    pairs = sorted(
        (times[i, j], i, j)
        for i in range(n) for j in range(m)
        if (i, j) not in forbidden
    )
    for t, i, j in pairs:
        amt = min(rem_s[i], rem_d[j])
        if amt > 1e-12:
            X[i, j] = amt
            rem_s[i] -= amt
            rem_d[j] -= amt

    total = float((times * X).sum())
    feasible = (rem_s.sum() < 1e-9 and rem_d.sum() < 1e-9)
    return X, total, feasible