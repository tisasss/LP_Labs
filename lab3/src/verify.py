"""Независимая проверка MILP-решения на NumPy."""
import numpy as np


def verify(res, proj, deps, sup, budget, tol=1e-5):
    n = len(proj)
    x = np.asarray(res.x[:n])
    y = np.asarray(res.x[n:])
    cost = proj["cost"].to_numpy(float)
    profit = proj["profit"].to_numpy(float)
    sup_of = proj["supplier"].to_numpy()
    sup_ids = sup["id"].tolist()
    sup_min = sup["min_batch"].to_numpy(float)
    idx = {pid: k for k, pid in enumerate(proj["id"])}

    lines, ok = [], True

    # Целочисленность
    fx = np.abs(x - np.round(x)).max()
    fy = np.abs(y - np.round(y)).max()
    lines.append(f"[integer]  max|x-round(x)|={fx:.3e}  max|y-round(y)|={fy:.3e}")
    ok &= max(fx, fy) <= tol

    # Бюджет
    total = (cost * x).sum()
    lines.append(f"[budget]   Σ cost_i·x_i = {total:.4f} ≤ {budget}")
    ok &= total <= budget + tol

    # Зависимости
    bad_deps = []
    for _, r in deps.iterrows():
        i, j = idx[r["if_project"]], idx[r["then_project"]]
        if x[i] > x[j] + tol:
            bad_deps.append((r["if_project"], r["then_project"]))
    if bad_deps:
        ok = False
        lines.append(f"[deps]     НАРУШЕНО: {bad_deps}")
    else:
        lines.append(f"[deps]     все {len(deps)} зависимостей выполнены")

    # Активация
    bad_act = []
    for s_idx, s_id in enumerate(sup_ids):
        for i, sid in enumerate(sup_of):
            if sid == s_id and x[i] > y[s_idx] + tol:
                bad_act.append(proj["id"][i])
    if bad_act:
        ok = False
        lines.append(f"[activate] НАРУШЕНО: {bad_act}")
    else:
        lines.append(f"[activate] x_i ≤ y_s выполнено")

    # Мин. партия
    bad_mb = []
    for s_idx, s_id in enumerate(sup_ids):
        vol = (cost[sup_of == s_id] * x[sup_of == s_id]).sum()
        if y[s_idx] > tol and vol < sup_min[s_idx] - tol:
            bad_mb.append(f"y_{s_id}=1, Σcost={vol:.2f} < min={sup_min[s_idx]}")
        if y[s_idx] < tol and vol > tol:
            bad_mb.append(f"y_{s_id}=0, Σcost={vol:.2f} > 0")
    if bad_mb:
        ok = False
        lines.append(f"[min_batch] НАРУШЕНО: {bad_mb}")
    else:
        lines.append(f"[min_batch] партии поставщиков корректны")

    # Целевая
    obj_np = -(profit * x).sum()  # в c стоит -profit
    lines.append(f"[obj]      NumPy={obj_np:.4f}  solver={res.fun:.4f}  "
                 f"|Δ|={abs(obj_np - res.fun):.3e}")
    ok &= abs(obj_np - res.fun) <= 1e-3 * max(1.0, abs(res.fun))

    lines.append(f"[result]   {'ДОПУСТИМО' if ok else 'НЕДОПУСТИМО'}")
    return ok, obj_np, lines