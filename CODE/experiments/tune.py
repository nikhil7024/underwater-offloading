"""D6.2 equal-budget tuning on VALIDATION seeds 0-9 (STUDY_PLAN §3–§4; EXPERIMENTS.md §Tuning).

Rule [ASSUMPTION, written 3 Dec]: a parameter the source paper reports keeps the paper's value; a parameter the
source does not report is tuned. Every tuned method gets the same budget: K = 5 configurations, each run on the 10
validation seeds of the default scenario (CODE/experiments/default_M.json). Selection: highest mean deadline
success; ties (within 0.1 percentage point) -> lower mean total energy. Evaluation seeds (1000+) are never used here.

  M1, M2, M3 : no parameters (reference rows only)
  M4 eta     : A14 does not report eta          -> {8056, 9521, 10986, 12451} cycles/bit (10/30/50/70 % points of
               the per-task c_b range U[7324, 14648]) + 5.8e4 (buoy-vs-cloud break-even, FIDELITY_M4)
  M5 alpha   : A2 sets alpha per user, no value -> {0.3, 0.5, 0.7, 0.9, 1.0}  (n_init fixed at 10)
  M6 V       : A12 / Q-TOP give no value        -> {0.1, 1, 10, 100, 1000} s
  M7 omega   : A8 reports omega 0.7, but omega is the same delay/energy weight as M5's alpha (alpha = 1 - omega),
               which is tuned -> tuned the same way (review 3 Dec #1): {0.1, 0.3, 0.5, 0.7, 0.9}, one actor each,
               trained 2000 episodes on training seeds 100000+. Since the D6.4 review (#1) the actors see the queue
               backlog (RESULTS/M7_training/bl_omega_<w>_s0/actor.npz; params carry "state": "backlog"). The earlier
               rows without backlog (RESULTS/M7_training/omega_<w>/) stay in grid_results.csv as an ablation and are
               listed in summary.txt, but only configurations in GRID can be chosen.

Scenario: default_M.json with c_b drawn per task (review 3 Dec #4). The first tuning (single c_b = 1e4) is kept in
RESULTS/tuning_v1_single_cb/ and is superseded.
Run: python3 CODE/experiments/tune.py   ->  RESULTS/tuning/grid_results.csv, chosen.json, summary.txt
"""
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
import sim  # noqa: E402
from methods import A14TierRule, A2MCMF, GreedyMinDelay, LocalOnly, LyapunovDPP, NearestAUV  # noqa: E402
from methods.ddpg_a8 import A8DDPG  # noqa: E402

SEEDS = list(range(10))
OUT = os.path.join(ROOT, "RESULTS", "tuning")
GRID = {
    "M1": [({}, lambda: LocalOnly())],
    "M2": [({}, lambda: NearestAUV())],
    "M3": [({}, lambda: GreedyMinDelay())],
    "M4": [({"eta": e}, (lambda e=e: A14TierRule(eta=e))) for e in (8056.0, 9521.0, 10986.0, 12451.0, 5.8e4)],
    "M5": [({"alpha": a}, (lambda a=a: A2MCMF(alpha=a, n_init=10, seed=0))) for a in (0.3, 0.5, 0.7, 0.9, 1.0)],
    "M6": [({"V": v}, (lambda v=v: LyapunovDPP(V=v))) for v in (0.1, 1.0, 10.0, 100.0, 1000.0)],
    "M7": [({"omega": w, "state": "backlog"},
            (lambda w=w: A8DDPG(os.path.join(ROOT, "RESULTS", "M7_training", f"bl_omega_{w}_s0", "actor.npz"), omega=w)))
           for w in (0.1, 0.3, 0.5, 0.7, 0.9)],
}


def main(only=None):
    cfg = sim.load_config(os.path.join(HERE, "default_M.json"))
    scen = {s: sim.generate(cfg, s) for s in SEEDS}
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "grid_results.csv")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {(r["method"], r["params"], int(r["seed"])) for r in csv.DictReader(f)}
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["method", "params", "seed", "success_rate", "total_energy_j", "mean_delay_success_s",
                        "n_tasks", "decide_s_mean", "config_hash"])
        for m, configs in GRID.items():
            if only and m not in only:
                continue
            for params, make in configs:
                ps = json.dumps(params, sort_keys=True)
                for s in SEEDS:
                    if (m, ps, s) in done:
                        continue
                    t0 = time.time()
                    sm = sim.run(cfg, scen[s], make()).summary()
                    w.writerow([m, ps, s, round(sm["success_rate"], 6), round(sm["total_energy_j"], 3),
                                round(sm["mean_delay_success_s"], 4), sm["n_tasks"], round(sm["decide_s_mean"], 6),
                                cfg["_config_hash"]])
                    f.flush()
                    print(f"{m} {ps} seed {s}: success {sm['success_rate']:.3f} ({time.time()-t0:.1f} s)", flush=True)
    summarize(path)


def summarize(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    agg = {}
    for r in rows:
        agg.setdefault((r["method"], r["params"]), []).append(r)
    lines, chosen = [], {}
    in_grid = {(m, json.dumps(p, sort_keys=True)) for m, cs in GRID.items() for p, _ in cs}
    lines.append(f"{'method':<6} {'params':<18} {'seeds':>5} {'success %':>10} {'sd':>6} {'energy J':>10} {'delay s':>8}")
    for (m, ps), rs in sorted(agg.items()):
        sr = np.array([float(r["success_rate"]) for r in rs]) * 100
        en = np.array([float(r["total_energy_j"]) for r in rs])
        dl = np.array([float(r["mean_delay_success_s"]) for r in rs])
        lines.append(f"{m:<6} {ps:<18} {len(rs):>5} {sr.mean():>10.2f} {sr.std(ddof=1) if len(rs) > 1 else 0:>6.2f} "
                     f"{en.mean():>10.0f} {np.nanmean(dl):>8.1f}")
        best = chosen.get(m)
        key = (round(sr.mean(), 1), -en.mean())
        if (m, ps) not in in_grid:
            lines[-1] += "   (not in GRID: ablation / superseded)"
            continue
        if len(rs) == len(SEEDS) and (best is None or key > best["key"]):
            chosen[m] = dict(params=json.loads(ps), success_pct=round(sr.mean(), 2), energy_j=round(en.mean(), 1),
                             key=key)
    for v in chosen.values():
        v.pop("key")
    with open(os.path.join(OUT, "chosen.json"), "w") as f:
        json.dump(chosen, f, indent=2)
    txt = "\n".join(lines) + "\n\nChosen (validation seeds 0-9):\n" + json.dumps(chosen, indent=2)
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write(__doc__ + "\n" + txt + "\n")
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
