"""Один запуск: LP-релаксация, MILP, сценарии, big-M, кривая масштаба."""
import subprocess, sys, time
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import (load_data, build_arrays, solve_lp, solve_milp)
from verify import verify
from greedy import greedy_solve

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
OUT = BASE / "out"; OUT.mkdir(exist_ok=True)


def run_one(proj, deps, sup, budget, name,
            bigm_override=None, forced=None, time_limit=120):
    c, A, lb, ub, n, S, BIG = build_arrays(proj, deps, sup, budget, bigm_override)
    if forced:
        idx = {pid: k for k, pid in enumerate(proj["id"])}
        for pid in forced:
            r = np.zeros(n + S); r[idx[pid]] = 1.0
            A = np.vstack([A, r]); lb = np.append(lb, 1.0); ub = np.append(ub, np.inf)

    t0 = time.time(); res_lp = solve_lp(c, A, lb, ub, n, S); t_lp = time.time() - t0
    t0 = time.time(); res_m = solve_milp(c, A, lb, ub, n, S, time_limit); t_m = time.time() - t0

    lp_obj_s = f"{res_lp.fun:.4f}" if res_lp.fun is not None else "None"
    milp_obj_s = f"{res_m.fun:.4f}" if res_m.fun is not None else "None"
    log = [f"=== {name} ===",
           f"LP:   status={res_lp.status} obj={lp_obj_s} time={t_lp:.3f}s",
           f"MILP: status={res_m.status} obj={milp_obj_s} time={t_m:.3f}s"]
    ok = False
    if res_m.success:
        ok, obj_np, vlines = verify(res_m, proj, deps, sup, budget)
        log.extend(vlines)
    else:
        log.append(f"MILP: {res_m.message}")
    (OUT / f"log_{name}.txt").write_text("\n".join(log), encoding="utf-8")

    gap = None
    if res_m.success and res_lp.success:
        gap = (res_m.fun - res_lp.fun) / max(1.0, abs(res_m.fun)) * 100
    return dict(res_lp=res_lp, res_milp=res_m, gap=gap,
                t_lp=t_lp, t_milp=t_m, ok=ok)


def decode(res, proj, sup):
    n = len(proj)
    x = np.round(res.x[:n]).astype(int)
    y = np.round(res.x[n:]).astype(int)
    chosen = proj.loc[x == 1, "id"].tolist()
    sups = sup.loc[y == 1, "id"].tolist()
    return chosen, sups


def knapsack_curve():
    """Кривая время/зазор на синтетических рюкзаках 10/20/40/80."""
    rng = np.random.default_rng(10027)
    rows = []
    for n in [10, 20, 40, 80]:
        for trial in range(3):
            cost = rng.integers(2, 10, size=n).astype(float)
            profit = cost * rng.uniform(1.2, 2.5, size=n)
            budget = cost.sum() * 0.5

            c = -profit
            A = np.array([cost]); lb = np.array([-np.inf]); ub = np.array([budget])
            t0 = time.time()
            rlp = solve_lp(c, A, lb, ub, n, 0)
            t_lp = time.time() - t0
            t0 = time.time()
            rm = solve_milp(c, A, lb, ub, n, 0, time_limit=30)
            t_m = time.time() - t0

            gap = None
            if rm.success and rlp.success:
                gap = (rm.fun - rlp.fun) / max(1.0, abs(rm.fun)) * 100

            rows.append({"n": n, "trial": trial, "t_lp": t_lp, "t_milp": t_m,
                         "gap_%": gap, "milp_status": rm.status})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scale_curve.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for n_val, grp in df.groupby("n"):
        ax[0].scatter([n_val] * len(grp), grp["t_milp"], color="tab:blue", alpha=0.7)
    ax[0].set_xlabel("размер задачи N")
    ax[0].set_ylabel("время MILP, с")
    ax[0].set_title("Время MILP: 10 / 20 / 40 / 80")
    ax[0].grid(True, alpha=0.3)

    for n_val, grp in df.groupby("n"):
        ax[1].scatter([n_val] * len(grp), grp["gap_%"].fillna(0), color="tab:red", alpha=0.7)
    ax[1].set_xlabel("размер задачи N")
    ax[1].set_ylabel("gap LP↔MILP, %")
    ax[1].set_title("Gap при увеличении размера")
    ax[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT / "scale_curve.png", dpi=150); plt.close()
    return df


def main():
    if not (DATA / "projects.csv").exists():
        print("Data not found — generating ...")
        subprocess.run([sys.executable, str(BASE / "src" / "generate_data.py")],
                       check=True)

    proj, deps, sup = load_data()

    # ---------- base ----------
    base = run_one(proj, deps, sup, 30.0, "base")
    chosen, sups = decode(base["res_milp"], proj, sup)

    df_x = pd.DataFrame({
        "project": proj["id"],
        "x_lp": np.round(base["res_lp"].x[:len(proj)], 4),
        "x_milp": np.round(base["res_milp"].x[:len(proj)]).astype(int),
        "selected": [int(v) for v in np.round(base["res_milp"].x[:len(proj)])],
    })
    df_x.to_csv(OUT / "solution_base.csv", index=False)
    lp_o = -base["res_lp"].fun if base["res_lp"].success else None
    m_o = -base["res_milp"].fun if base["res_milp"].success else None
    print(f"\nBASE: выбраны {len(chosen)} проектов: {chosen}")
    print(f"      поставщики: {sups}")
    print(f"      LP obj = {lp_o if lp_o is None else round(lp_o, 2)}, "
          f"MILP obj = {m_o if m_o is None else round(m_o, 2)}, "
          f"gap = {base['gap'] if base['gap'] is None else round(base['gap'], 2)}%")

    # ---------- deficit: B=20 ----------
    deficit = run_one(proj, deps, sup, 20.0, "deficit")
    chosen_d, sups_d = decode(deficit["res_milp"], proj, sup) if deficit["res_milp"].success else ([], [])
    print(f"DEFICIT (B=20): {chosen_d}")
    if deficit["gap"] is not None:
        print(f"      gap = {deficit['gap']:.2f}%")

    # ---------- stress: B=15 + обязательные R&D1 и Стр1 ----------
    stress = run_one(proj, deps, sup, 15.0, "stress",
                     forced=["R&D1", "Стр1"])
    print(f"STRESS (B=15 + forced R&D1,Стр1): status = {stress['res_milp'].status} "
          f"({stress['res_milp'].message})")

    # ---------- greedy ----------
    x_g, y_g, obj_g = greedy_solve(proj, deps, sup, 30.0)
    chosen_g = proj.loc[x_g == 1, "id"].tolist()
    gap_g = None
    if base["res_milp"].success:
        best = -base["res_milp"].fun
        gap_g = (best - obj_g) / max(1.0, abs(best)) * 100
    print(f"GREEDY: {chosen_g}, obj={obj_g:.2f}, gap={gap_g:.2f}%")

    # ---------- greedy на deficit (B=20) ----------
    x_gd, y_gd, obj_gd = greedy_solve(proj, deps, sup, 20.0)
    gap_gd = None
    if deficit["res_milp"].success:
        best_d = -deficit["res_milp"].fun
        gap_gd = (best_d - obj_gd) / max(1.0, abs(best_d)) * 100
    print(f"GREEDY на deficit (B=20): obj={obj_gd:.2f}, gap={gap_gd:.2f}%")

    # ---------- big-M тест ----------
    bigm_run = run_one(proj, deps, sup, 30.0, "bigm_huge", bigm_override=1e6)
    bm_o = -bigm_run["res_milp"].fun if bigm_run["res_milp"].success else None
    print(f"BIG-M=1e6: MILP time = {bigm_run['t_milp']:.3f}s "
          f"(vs base {base['t_milp']:.3f}s), obj = {bm_o}")

    # ---------- scale curve ----------
    print("\nСтрою кривую масштаба (10/20/40/80)...")
    curve = knapsack_curve()

    # ---------- summary ----------
    summ = pd.DataFrame([
        {"scenario": "base",    "budget": 30, "LP_obj": -base["res_lp"].fun if base["res_lp"].success else None,
         "MILP_obj": -base["res_milp"].fun if base["res_milp"].success else None,
         "gap_%": base["gap"], "t_milp_s": base["t_milp"], "verify_ok": base["ok"]},
        {"scenario": "deficit", "budget": 20,
         "LP_obj": -deficit["res_lp"].fun if deficit["res_lp"].success else None,
         "MILP_obj": -deficit["res_milp"].fun if deficit["res_milp"].success else None,
         "gap_%": deficit["gap"], "t_milp_s": deficit["t_milp"], "verify_ok": deficit["ok"]},
        {"scenario": "stress",  "budget": 15,
         "LP_obj": -stress["res_lp"].fun if stress["res_lp"].success else None,
         "MILP_obj": -stress["res_milp"].fun if stress["res_milp"].success else None,
         "gap_%": stress["gap"], "t_milp_s": stress["t_milp"], "verify_ok": stress["ok"]},
        {"scenario": "greedy",  "budget": 30, "LP_obj": None, "MILP_obj": obj_g,
         "gap_%": gap_g, "t_milp_s": None, "verify_ok": True},
        {"scenario": "bigm_huge", "budget": 30,
         "LP_obj": -bigm_run["res_lp"].fun if bigm_run["res_lp"].success else None,
         "MILP_obj": -bigm_run["res_milp"].fun if bigm_run["res_milp"].success else None,
         "gap_%": bigm_run["gap"], "t_milp_s": bigm_run["t_milp"], "verify_ok": bigm_run["ok"]},
        {"scenario": "greedy_B20", "budget": 20, "LP_obj": None, "MILP_obj": obj_gd,
         "gap_%": gap_gd, "t_milp_s": None, "verify_ok": True},
    ])
    summ.to_csv(OUT / "scenarios_summary.csv", index=False)
    print("\n", summ.to_string(index=False))
    print(f"\nГотово. Результаты: {OUT}")


if __name__ == "__main__":
    main()