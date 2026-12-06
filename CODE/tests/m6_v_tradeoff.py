"""M6 V trade-off on a small run (STUDY_PLAN Day 5; D4.1 note for M6). VALIDATION seeds 0-4 only – not results.

Run: python3 CODE/tests/m6_v_tradeoff.py   Output: CODE/tests/m6_v_tradeoff_output.txt
Scenario: CODE/experiments/default_M.json (20 nodes, 5 AUVs, λ 1.0, c_b 1e4, D 120 s, drop at deadline).
Two AUV energy budgets (Q-TOP Eq. (26), Ē = E_bat·Δt/T_mission, E_bat = 2.16e6 J [CRUZ]):
  'default' T_mission = 24 h  -> Ē = 375.0 J/slot (hover alone uses 225 J/slot)
  'tight'   Ē = 240 J/slot    -> only 15 J/slot per AUV left for task energy
Reported per V: deadline success, mean delay of successful tasks, AUV task energy (auv_rx + auv_tx +
server_compute_auv), node energy (node_tx + node_compute), largest virtual queue Z reached (any AUV,
any slot, mean over seeds), share of tasks per target.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import sim  # noqa: E402
from methods.lyapunov import LyapunovDPP  # noqa: E402

SEEDS = range(5)
VS = (0.0, 0.1, 1.0, 10.0, 100.0, 1000.0)
BUDGETS = {"default (Ē 375 J/slot)": 24 * 3600.0, "tight (Ē 240 J/slot)": 2.16e6 * 15 / 240.0}


def main():
    cfg = sim.load_config(os.path.join(HERE, "..", "experiments", "default_M.json"))
    scen = {s: sim.generate(cfg, s) for s in SEEDS}
    print(__doc__)
    for bname, mission in BUDGETS.items():
        print(f"Budget {bname}")
        print(f"{'V':>8} {'success':>9} {'delay_s':>9} {'AUV task E [J]':>15} {'node E [J]':>11} {'max Z [J]':>11}"
              f"  targets (local/auv/buoy/cloud)")
        for V in VS:
            succ, dly, ea, en_, zs, tg = [], [], [], [], [], np.zeros(4)
            for s in SEEDS:
                m = LyapunovDPP(V=V, mission_s=mission)
                r = sim.run(cfg, scen[s], m)
                sm = r.summary()
                succ.append(sm["success_rate"])
                dly.append(sm["mean_delay_success_s"])
                e = r.energy_j
                ea.append(sum(e.get(k, 0.0) for k in ("auv_rx", "auv_tx", "server_compute_auv")))
                en_.append(e.get("node_tx", 0.0) + e.get("node_compute", 0.0))
                zs.append(float(np.max(np.array(m.z_history))))
                for i, k in enumerate(("local", "auv", "buoy", "cloud")):
                    tg[i] += sm["targets"].get(k, 0)
            tg = tg / tg.sum() * 100
            print(f"{V:>8g} {np.mean(succ)*100:>8.1f}% {np.nanmean(dly):>9.1f} {np.mean(ea):>15.0f} "
                  f"{np.mean(en_):>11.0f} {np.mean(zs):>11.1f}  {tg[0]:.0f}/{tg[1]:.0f}/{tg[2]:.0f}/{tg[3]:.0f} %")
        print()


if __name__ == "__main__":
    main()
