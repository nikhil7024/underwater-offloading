"""Two probes (validation seeds 0-9, default_M.json with per-task c_b; tuned parameters).
(1) Action-space bound for M7: M3's greedy rule restricted to M7's routes (local, or the nearest AUV with an offload
    fraction in {0.1, ..., 1.0}; no buoy, cloud or other AUV).
(2) Cloud use of tuned M3-M6 at lambda 0.4 / 1.0 / 1.2.
Run: python3 CODE/experiments/probe_m7_bound_and_cloud_use.py [1|2 [lambda]]  ->  RESULTS/tuning/probe_m7_action_space_bound.txt (1) or probe_cloud_use_lam<lambda>.txt (2)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
import sim  # noqa: E402
from methods import A14TierRule, A2MCMF, GreedyMinDelay, LyapunovDPP  # noqa: E402
from sim import Assignment  # noqa: E402


class GreedyM7Routes(GreedyMinDelay):
    name = "greedy on M7's routes"

    @staticmethod
    def candidates(state, task):
        j = int(state.nearest_auv[task.node])
        return [Assignment("local")] + [Assignment("auv", auv=j, split=s) for s in np.round(np.arange(0.1, 1.01, 0.1), 2)]


def main(which):
    out = [__doc__]
    if which == "1":
        cfg = sim.load_config(os.path.join(HERE, "default_M.json"))
        for name, mk in (("greedy on M7 routes", GreedyM7Routes), ("M3 greedy (all routes)", GreedyMinDelay)):
            s = [sim.run(cfg, sim.generate(cfg, k), mk()).summary() for k in range(10)]
            sr = np.array([x["success_rate"] for x in s]) * 100
            out.append(f"{name:<24} success {sr.mean():6.2f} % (sd {sr.std(ddof=1):.2f}), energy "
                       f"{np.mean([x['total_energy_j'] for x in s])/1e3:.1f} kJ")
    else:
        M = {"M3": GreedyMinDelay, "M4": lambda: A14TierRule(eta=5.8e4), "M5": lambda: A2MCMF(alpha=0.9, n_init=10, seed=0),
             "M6": lambda: LyapunovDPP(V=1000.0)}
        lams = [float(sys.argv[2])] if len(sys.argv) > 2 else (0.4, 1.0, 1.2)
        for lam in lams:
            cfg = sim.load_config(os.path.join(HERE, "default_M.json"), {"lambda_per_node_per_slot": lam})
            row = []
            for m, mk in M.items():
                n = sum(sim.run(cfg, sim.generate(cfg, k), mk()).summary()["targets"].get("cloud", 0) for k in range(10))
                row.append(f"{m} {n}")
            out.append(f"lambda {lam}: cloud tasks over 10 seeds: " + ", ".join(row))
    txt = "\n".join(out)
    with open(os.path.join(ROOT, "RESULTS", "tuning", {"1": "probe_m7_action_space_bound", "2": "probe_cloud_use"}[which] + (f"_lam{sys.argv[2]}" if which == "2" and len(sys.argv) > 2 else "") + ".txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "1")
