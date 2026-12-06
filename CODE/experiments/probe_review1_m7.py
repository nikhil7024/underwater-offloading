"""review_1 #3 (4 Dec 2026) – one probe of M7's gap: a deadline term in the reward.
Probe actors: RESULTS/M7_training/probe_deadline_s{0,1,2}/ (train_ddpg_a8.py --omega 0.3 --seed j --deadline-penalty 120:
every task whose estimated finish is after its deadline costs (1-omega)*120 extra; all else as the default M7).
Reference actors: the default M7 (RESULTS/M7_training/omega_0.3, omega_0.3_s1, omega_0.3_s2), same omega, layout, episodes.
Validation seeds 0-9 of default_M.json only (the evaluation seeds stay unseen). M7 = mean over its 3 actors, as in S1-S5.
Rule fixed before the runs: the probe is a diagnostic; M7 in S1-S5 is NOT replaced (retraining every setting is out of
time). The paper reports the probe result either way.
Output: RESULTS/tuning/probe_review1_m7.txt.   Run: python3 CODE/experiments/probe_review1_m7.py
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
SETS = {"default (A8 reward)": [os.path.join(TR, d, "actor.npz") for d in ("omega_0.3", "omega_0.3_s1", "omega_0.3_s2")],
        "deadline penalty 120 s": [os.path.join(TR, f"probe_deadline_s{j}", "actor.npz") for j in range(3)]}


def main():
    cfg = sim.load_config(os.path.join(HERE, "default_M.json"))
    scen = {s: sim.generate(cfg, s) for s in range(10)}
    L = [__doc__]
    for name, paths in SETS.items():
        per = []
        for j, p in enumerate(paths):
            sm = [sim.run(cfg, scen[s], A8DDPG(p, omega=0.3)).summary() for s in range(10)]
            sr = 100 * np.mean([x["success_rate"] for x in sm])
            en = np.mean([x["total_energy_j"] - x["energy_j"].get("auv_hover", 0.0) for x in sm]) / 1e3
            per.append((sr, en))
            L.append(f"{name:<24} actor {j}: success {sr:6.2f} %, energy excl. AUV hover {en:6.2f} kJ")
        a = np.array(per)
        L.append(f"{name:<24} mean of 3: success {a[:, 0].mean():6.2f} % (sd across actors {a[:, 0].std(ddof=1):.2f}), "
                 f"energy excl. AUV hover {a[:, 1].mean():6.2f} kJ")
    txt = "\n".join(L)
    with open(os.path.join(ROOT, "RESULTS", "tuning", "probe_review1_m7.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
