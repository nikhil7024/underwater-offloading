"""Sanity run of M1-M4 on the default M scenario, VALIDATION seeds 0-9 only (not results; 2026-12-03).
Run: python3 CODE/tests/methods_sanity_validation.py   Output: methods_sanity_validation_output.txt"""
import os, sys, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import sim
from methods import LocalOnly, NearestAUV, GreedyMinDelay, A14TierRule
cfg = sim.load_config(os.path.join(HERE, "..", "experiments", "default_M.json"))
methods = [LocalOnly(), NearestAUV(), GreedyMinDelay(), A14TierRule(eta=2e4), A14TierRule(eta=1e4)]
labels = ["M1", "M2", "M3", "M4 eta 2e4 (buoy)", "M4 eta 1e4 (cloud)"]
print("default M, lambda 1.0, c_b 1e4, drop at deadline; validation seeds 0-9 (mean over seeds)")
print(f"{'method':<20}{'success':>9}{'delay ok [s]':>14}{'energy [kJ]':>13}{'w/o AUV hover [kJ]':>20}  targets (share)")
for m, lab in zip(methods, labels):
    sr, dl, et, ex, tg = [], [], [], [], collections.Counter()
    for seed in range(10):
        r = sim.run(cfg, sim.generate(cfg, seed), m); s = r.summary()
        sr.append(s["success_rate"]); dl.append(s["mean_delay_success_s"]); et.append(s["total_energy_j"])
        ex.append(s["total_energy_j"] - s["energy_j"]["auv_hover"])
        for t in r.tasks: tg[t["target"] + ("/" + t["via"] if t.get("via") else "")] += 1
    n = sum(tg.values())
    print(f"{lab:<20}{np.mean(sr)*100:8.1f}%{np.nanmean(dl):14.1f}{np.mean(et)/1e3:13.2f}{np.mean(ex)/1e3:20.2f}  "
          + ", ".join(f"{k} {v/n*100:.0f}%" for k, v in tg.most_common()))
sc = sim.generate(cfg, 0)
g1 = sc.d_node_auv.min(1); g2 = sc.d_node_buoy
print(f"\nseed 0 geometry: nodes with gamma1 > gamma2 (A14 would skip the AUV): {(g1 > g2).sum()} of {len(g1)}")
