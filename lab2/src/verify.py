"""Независимая проверка решения задачи о назначениях на NumPy."""
import numpy as np


def verify(res, meta, tol=1e-7):
    n, m = meta["n"], meta["m"]
    X = np.asarray(res.x).reshape(n, m)
    supply, demand = meta["supply"], meta["demand"]
    times, forbidden = meta["times"], meta["forbidden"]

    lines, ok = [], True

    # Баланс
    for i in range(n):
        s = X[i].sum()
        if abs(s - supply[i]) > tol:
            ok = False
            lines.append(f"[supply] B{i+1}: {s:.3e} != {supply[i]}")
    for j in range(m):
        d = X[:, j].sum()
        if abs(d - demand[j]) > tol:
            ok = False
            lines.append(f"[demand] O{j+1}: {d:.3e} != {demand[j]}")
    if not any(l.startswith("[supply") or l.startswith("[demand") for l in lines):
        lines.append("[balance] все supply и demand выполнены")

    # Границы
    low = np.maximum(0.0, -X).max()
    high = np.maximum(0.0, X - 1.0).max()
    lines.append(f"[bounds]  нижн.нарушено={low:.3e}; верхн.нарушено={high:.3e}")
    ok &= (low <= tol and high <= tol)

    # Запреты
    for (i, j) in forbidden:
        if X[i, j] > tol:
            ok = False
            lines.append(f"[forbidden] ({i+1},{j+1}) = {X[i,j]:.3e}")

    # Целевая функция
    obj_np = float((times * X).sum())
    lines.append(f"[obj]     NumPy={obj_np:.4f} | solver={res.fun:.4f} | "
                 f"|Δ|={abs(obj_np - res.fun):.3e}")
    ok &= abs(obj_np - res.fun) <= 1e-3 * max(1.0, abs(res.fun))

    lines.append(f"[result]  {'ДОПУСТИМО' if ok else 'НЕДОПУСТИМО'}")
    return ok, obj_np, lines