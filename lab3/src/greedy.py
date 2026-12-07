"""Жадная эвристика: сортировка по profit/cost."""
import numpy as np


def greedy_solve(proj, deps, sup, budget):
    n, S = len(proj), len(sup)
    cost = proj["cost"].to_numpy(float)
    profit = proj["profit"].to_numpy(float)
    sup_of = proj["supplier"].to_numpy()
    sup_ids = sup["id"].tolist()
    sup_min = sup["min_batch"].to_numpy(float)
    idx = {pid: k for k, pid in enumerate(proj["id"])}

    deps_map = {}
    for _, r in deps.iterrows():
        deps_map.setdefault(r["if_project"], []).append(r["then_project"])

    def all_deps(pid, seen=None):
        if seen is None: seen = set()
        if pid in seen: return []
        seen.add(pid)
        out = []
        for d in deps_map.get(pid, []):
            out.extend(all_deps(d, seen))
            out.append(d)
        return list(dict.fromkeys(out))

    x = np.zeros(n, dtype=int)
    total = 0.0
    order = np.argsort(-(profit / cost))

    for i in order:
        if x[i] == 1: continue
        pid = proj["id"][i]
        needed = [pid] + all_deps(pid)
        to_add = [idx[p] for p in needed if x[idx[p]] == 0]
        add_cost = cost[to_add].sum()
        if total + add_cost <= budget:
            for k in to_add: x[k] = 1
            total += add_cost

    y = np.zeros(S, dtype=int)
    for s_idx, s_id in enumerate(sup_ids):
        if (x[sup_of == s_id] > 0).any():
            vol = (cost[sup_of == s_id] * x[sup_of == s_id]).sum()
            if vol >= sup_min[s_idx]:
                y[s_idx] = 1
            else:
                for k in range(n):
                    if sup_of[k] == s_id: x[k] = 0
                y[s_idx] = 0

    obj = (profit * x).sum()
    return x, y, obj