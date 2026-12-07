"""Один запуск: 4 сценария + жадная эвристика + графы."""
import subprocess
import sys
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

from model import load_data, build_model, solve
from verify import verify
from greedy import greedy_solve

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
OUT = BASE / "out"; OUT.mkdir(exist_ok=True)


def scenario(times, supply, demand, name, max_cap=1, forbidden=None):
    c, A_eq, b_eq, A_ub, b_ub, bounds, meta = build_model(
        times, supply, demand, max_cap, forbidden)
    res = solve(c, A_eq, b_eq, A_ub, b_ub, bounds)

    log = [f"=== Сценарий: {name} ===",
           f"status = {res.status} ({res.message})"]
    if res.success:
        ok, obj_np, vlines = verify(res, meta)
        log.append(f"obj(solver) = {res.fun:.4f}")
        log.extend(vlines)
        X = np.asarray(res.x).reshape(meta["n"], meta["m"])
    else:
        ok, obj_np, X = False, None, None
        log.append("Решение не получено — infeasible.")

    (OUT / f"log_{name}.txt").write_text("\n".join(log), encoding="utf-8")
    return res, meta, ok, obj_np, X


def draw_assignment(br, ob, X, title, filename):
    G = nx.DiGraph()
    for bid in br["id"]:
        G.add_node(bid, bipartite=0)
    for oid in ob["id"]:
        G.add_node(oid, bipartite=1)
    if X is not None:
        for i, bid in enumerate(br["id"]):
            for j, oid in enumerate(ob["id"]):
                if X[i, j] > 1e-6:
                    G.add_edge(bid, oid, weight=float(X[i, j]))

    pos = {}
    for i, bid in enumerate(br["id"]):
        pos[bid] = (-1, -i)
    for j, oid in enumerate(ob["id"]):
        pos[oid] = (1, -j)

    fig, ax = plt.subplots(figsize=(10, 6))
    nx.draw_networkx_edges(G, pos, ax=ax, arrows=True,
                           edge_color="tab:blue", width=2)
    nx.draw_networkx_nodes(G, pos, nodelist=br["id"], node_color="tab:orange",
                           node_size=1700, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=ob["id"], node_color="tab:green",
                           node_size=1700, ax=ax)
    labels = {r["id"]: f"{r['id']}\n{r['name']}" for _, r in br.iterrows()}
    labels.update({r["id"]: f"{r['id']}\n{r['name']}" for _, r in ob.iterrows()})
    nx.draw_networkx_labels(G, pos, labels, font_size=7, ax=ax)
    edge_labels = {(u, v): f"{d['weight']:.2f}" for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=8, ax=ax)
    ax.set_title(title)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=150)
    plt.close()


def main():
    if not (DATA / "times.csv").exists():
        print("Data not found — generating with seed 10027 ...")
        subprocess.run([sys.executable, str(BASE / "src" / "generate_data.py")],
                       check=True)

    br, ob, times_df = load_data()
    times = times_df.values.astype(float)
    n, m = times.shape
    supply0 = np.ones(n)
    demand0 = np.ones(m)

    # --- base
    res_b, meta_b, ok_b, obj_b, X_b = scenario(times, supply0, demand0, "base")
    pd.DataFrame(X_b, index=br["id"], columns=ob["id"]).to_csv(
        OUT / "solution_base.csv")
    draw_assignment(br, ob, X_b, "Базовый сценарий", "network_base.png")

    # --- no_edge: запрет самой загруженной пары
    i_star, j_star = np.unravel_index(np.argmax(X_b), X_b.shape)
    forbidden = [(int(i_star), int(j_star))]
    res_e, meta_e, ok_e, obj_e, X_e = scenario(
        times, supply0, demand0, "no_edge", forbidden=forbidden)
    draw_assignment(br, ob, X_e,
                    f"Отказ дуги B{i_star+1}→O{j_star+1}",
                    "network_no_edge.png")

    # --- growth: 7-й объект + 7-я бригада (аутсорс)
    big = times.max() * 1.5
    times_g = np.vstack([times, np.full(m, big)])
    times_g = np.hstack([times_g, np.full((n + 1, 1), big)])
    br_g = pd.concat([br, pd.DataFrame({"id": ["B7"], "name": ["Аутсорс"]})],
                     ignore_index=True)
    ob_g = pd.concat([ob, pd.DataFrame({"id": ["O7"], "name": ["Новый объект"]})],
                     ignore_index=True)
    res_g, meta_g, ok_g, obj_g, X_g = scenario(
        times_g, np.ones(n + 1), np.ones(m + 1), "growth")
    draw_assignment(br_g, ob_g, X_g,
                    "Рост: 7 объектов (1 уходит на аутсорс)",
                    "network_growth.png")

    # --- stress: O1 и O5 требуют по 2 бригады, supply=6 → infeasible
    demand_s = demand0.copy()
    demand_s[0] = 2.0
    demand_s[4] = 2.0
    res_s, meta_s, ok_s, obj_s, X_s = scenario(
        times, supply0, demand_s, "stress")

    # --- greedy
    X_gr, obj_gr, feas_gr = greedy_solve(times, supply0, demand0)
    pd.DataFrame(X_gr, index=br["id"], columns=ob["id"]).to_csv(
        OUT / "solution_greedy.csv")
    draw_assignment(br, ob, X_gr, "Жадная эвристика", "network_greedy.png")

    # --- summary
    summ = pd.DataFrame([
        {"scenario": "base",    "status": res_b.message, "objective": obj_b, "verify_ok": ok_b},
        {"scenario": "no_edge", "status": res_e.message, "objective": obj_e, "verify_ok": ok_e},
        {"scenario": "growth",  "status": res_g.message, "objective": obj_g, "verify_ok": ok_g},
        {"scenario": "stress",  "status": res_s.message, "objective": obj_s, "verify_ok": ok_s},
        {"scenario": "greedy",  "status": "heuristic",   "objective": obj_gr, "verify_ok": feas_gr},
    ])
    summ.to_csv(OUT / "scenarios_summary.csv", index=False)
    print(summ.to_string(index=False))
    print(f"\nГотово. Результаты в: {OUT}")


if __name__ == "__main__":
    main()