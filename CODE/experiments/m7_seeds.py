"""D6.4 review #1 and #3: M7 at the chosen omega (0.3) with 3 training seeds, for both state layouts.
  backlog : A8 state + cycles + queue backlog (RESULTS/M7_training/bl_omega_0.3_s{0,1,2}/)
  a8      : A8 state + cycles, no backlog     (RESULTS/M7_training/omega_0.3/ = seed 0, omega_0.3_s{1,2}/)
Validation seeds 0-9 of default_M.json (per-task c_b). For each layout: success and energy per training seed, the
mean over the 3 training seeds, and the spread across training seeds (sd of the 3 per-actor means).
Rule (written before the runs): the layout with the higher 3-seed mean success is used for M7 in S1-S5; ties
(<= 0.1 point) go to the backlog layout (information parity with M3, M5, M6).
Run: python3 CODE/experiments/m7_seeds.py  ->  RESULTS/tuning/m7_seeds.txt
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
import sim  # noqa: E402
from methods.ddpg_a8 import A8DDPG  # noqa: E402

TR = os.path.join(ROOT, "RESULTS", "M7_training")
ACTORS = {"backlog": [os.path.join(TR, f"bl_omega_0.3_s{k}", "actor.npz") for k in range(3)],
          "a8": [os.path.join(TR, "omega_0.3", "actor.npz")] + [os.path.join(TR, f"omega_0.3_s{k}", "actor.npz")
                                                                 for k in (1, 2)]}


def main():
    cfg = sim.load_config(os.path.join(HERE, "default_M.json"))
    scen = {s: sim.generate(cfg, s) for s in range(10)}
    lines = [__doc__]
    res = {}
    for lay, paths in ACTORS.items():
        per = []
        for k, p in enumerate(paths):
            sm = [sim.run(cfg, scen[s], A8DDPG(p, omega=0.3)).summary() for s in range(10)]
            sr = 100 * np.mean([x["success_rate"] for x in sm])
            en = np.mean([x["total_energy_j"] for x in sm]) / 1e3
            per.append((sr, en))
            lines.append(f"{lay:<8} training seed {k}: success {sr:6.2f} %, energy {en:6.2f} kJ")
        a = np.array(per)
        res[lay] = a[:, 0].mean()
        lines.append(f"{lay:<8} mean of 3: success {a[:, 0].mean():6.2f} % (spread across training seeds sd "
                     f"{a[:, 0].std(ddof=1):.2f}), energy {a[:, 1].mean():6.2f} kJ")
    pick = "backlog" if res["backlog"] >= res["a8"] - 0.1 else "a8"
    lines.append(f"\nUsed for M7 in S1-S5: {pick} layout")
    txt = "\n".join(lines)
    with open(os.path.join(ROOT, "RESULTS", "tuning", "m7_seeds.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
