"""review_1 #1 and #11 (4 Dec 2026): how close is M6 (Lyapunov DPP, V = 1000) to M3-all (greedy over any AUV)?
(a) validation seeds 0-9 (default_M.json): success and energy without the AUV hover term of M3, M3-all and M6
    (the reviewer's table), and the largest energy virtual queue Z_j(t) of M6;
(b) evaluation seeds 1000-1019 (RESULTS/S1, read from tasks.csv): share of tasks with the same route
    (target, via, AUV) and the same outcome in M6 and M3-all, and M6's largest Z_j(t) (M6 re-run, not saved).
(c) share of AUV uploads to a non-nearest AUV (S1). Output: RESULTS/S1/m6_vs_m3all.txt.   Run: python3 CODE/experiments/check_m6_vs_m3all.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
import sim  # noqa: E402
from methods import GreedyMinDelay, GreedyMinDelayAll, LyapunovDPP  # noqa: E402


def nonhover_kj(sm):
    return (sm["total_energy_j"] - sm["energy_j"].get("auv_hover", 0.0)) / 1e3


def main():
    cfg = sim.load_config(os.path.join(HERE, "default_M.json"))
    L = [__doc__, "(a) validation seeds 0-9"]
    res = {k: [] for k in ("M3", "M3all", "M6")}
    zval = 0.0
    for s in range(10):
        sc = sim.generate(cfg, s)
        for k, make in (("M3", GreedyMinDelay), ("M3all", GreedyMinDelayAll), ("M6", lambda: LyapunovDPP(V=1000.0))):
            m = make()
            sm = sim.run(cfg, sc, m).summary()
            res[k].append((100 * sm["success_rate"], nonhover_kj(sm)))
            if k == "M6":
                zval = max(zval, max(float(z.max()) for z in m.z_history))
    for k, v in res.items():
        a = np.array(v)
        L.append(f"  {k:<6} success {a[:, 0].mean():6.2f} %   energy excl. AUV hover {a[:, 1].mean():6.2f} kJ")
    same_seed = sum(abs(x[0] - y[0]) < 1e-9 for x, y in zip(res["M3all"], res["M6"]))
    L.append(f"  M3all and M6 have the same success on {same_seed} of 10 seeds; M6 max Z_j(t) = {zval:.3f} J")
    L.append("(b) evaluation seeds 1000-1019 (RESULTS/S1)")
    same = tot = same_ok = 0
    zev = 0.0
    for s in range(1000, 1020):
        a = pd.read_csv(os.path.join(ROOT, "RESULTS", "S1", "M3all", f"seed{s}", "tasks.csv")).fillna(-1)
        b = pd.read_csv(os.path.join(ROOT, "RESULTS", "S1", "M6", f"seed{s}", "tasks.csv")).fillna(-1)
        eq = (a.target == b.target) & (a.via == b.via) & (a.auv == b.auv)
        same, tot, same_ok = same + int(eq.sum()), tot + len(a), same_ok + int((a.success == b.success).sum())
        m = LyapunovDPP(V=1000.0)
        sim.run(cfg, sim.generate(cfg, s), m)
        zev = max(zev, max(float(z.max()) for z in m.z_history))
    L.append(f"  same route: {same} of {tot} tasks ({100 * same / tot:.1f} %); same outcome: {same_ok} of {tot} "
             f"({100 * same_ok / tot:.1f} %); M6 max Z_j(t) = {zev:.3f} J "
             f"(per-slot budget {m.e_bar:.0f} J > hover {m.hover_j:.0f} J + AUV task energy in every slot)")
    # (c) share of AUV uploads that go to an AUV other than the node's nearest (S1, evaluation seeds)
    for k in ("M3", "M3all", "M6"):
        n_non = n_up = 0
        for s in range(1000, 1020):
            near = np.argmin(sim.generate(cfg, s).d_node_auv, axis=1)
            t = pd.read_csv(os.path.join(ROOT, "RESULTS", "S1", k, f"seed{s}", "tasks.csv"))
            u = t[t.target == "auv"]
            n_non, n_up = n_non + int((u.auv.values != near[u.node.values]).sum()), n_up + len(u)
        L.append(f"(c) {k:<6} AUV uploads to a non-nearest AUV: {n_non} of {n_up} ({100 * n_non / max(n_up, 1):.1f} %)")
    txt = "\n".join(L)
    with open(os.path.join(ROOT, "RESULTS", "S1", "m6_vs_m3all.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
