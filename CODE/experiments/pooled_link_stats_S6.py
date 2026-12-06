"""Review 2 N9 (6 Dec 2026): S6 link statistics pooled over all acoustic transmissions of the 20 evaluation seeds.
link_stats_S6.csv (stats_S6.py) averages each run's own median over seeds, which one run can dominate; the
per-transmission log is not saved, so this script re-runs the S6 settings at lambda 1.0 (L1-L3; deterministic, same
configs and seeds as run_S6.py, so the runs are identical) and pools sim.SimResult.link_log.
M7 pools its 3 actors. Output: RESULTS/S6/link_stats_pooled_S6.csv.  Run: python3 CODE/experiments/pooled_link_stats_S6.py
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import sim  # noqa: E402
from methods.ddpg_a8 import A8DDPG  # noqa: E402
from run_S2 import METHODS, m7_actors  # noqa: E402
from run_S6 import LEVELS, SEEDS  # noqa: E402

LAM = 1.0


def main():
    rows = []
    for lev in ("L1", "L2", "L3"):
        cfg = sim.load_config(os.path.join(HERE, "default_M.json"),
                              overrides={"lambda_per_node_per_slot": LAM, "impairment": LEVELS[lev]})
        actors = m7_actors(LAM)
        logs = {m: [] for m in list(METHODS) + ["M7"]}
        for s in SEEDS:
            sc = sim.generate(cfg, s)
            for m, (_, make) in METHODS.items():
                logs[m] += sim.run(cfg, sc, make()).link_log
            for p in actors:
                logs["M7"] += sim.run(cfg, sc, A8DDPG(p, omega=0.3)).link_log
        for m, lg in logs.items():
            if not lg:
                rows.append(dict(level=lev, lam=LAM, method=m, n_tx_stages=0))
                continue
            sinr = np.array([x[2] for x in lg])
            fac = np.array([x[5] / x[4] for x in lg], float)
            fin = fac[np.isfinite(fac)]
            rows.append(dict(level=lev, lam=LAM, method=m, n_tx_stages=len(lg),
                             sinr_db_median=float(np.median(sinr)), sinr_db_p10=float(np.percentile(sinr, 10)),
                             share_never_finish=float(np.isinf(fac).mean()),
                             airtime_factor_median_finite=float(np.median(fin)) if fin.size else None))
        print(lev, "done", flush=True)
    with open(os.path.join(ROOT, "RESULTS", "S6", "link_stats_pooled_S6.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
