"""Day 7 – retrain M7 for S2 (EXPERIMENTS.md §5): every lambda except 1.0, omega 0.3, A8 state + cycles (no backlog),
A8 DDPG settings of train_ddpg_a8.py (2000 episodes, 2 h budget), training seeds j = 0, 1, 2 (same as the lambda-1.0
actors omega_0.3 / _s1 / _s2). Episode scenarios use training seeds 100000+ (train_ddpg_a8.py), never 0-9 or 1000+.
Config: CODE/experiments/default_M_lam<l>.json = default_M.json with only lambda_per_node_per_slot changed.
Output: RESULTS/M7_training/S2_lam<l>_s<j>/ (actor.npz, meta.json, training_curve.csv, checkpoint.pt, train.log).
Resumable: each job runs in 9-minute chunks until meta.json says it stopped; WORKERS jobs at a time.
Run: python3 CODE/experiments/train_M7_S2.py
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
LAMS = ["0.1", "0.4", "0.8", "1.2", "1.4", "1.6"]
WORKERS = int(os.environ.get("WORKERS", "2"))


def done(out):
    p = os.path.join(out, "meta.json")
    if not os.path.exists(p):
        return False
    return json.load(open(p)).get("stopped") is not None


def job(lam, j):
    out = os.path.join(ROOT, "RESULTS", "M7_training", f"S2_lam{lam}_s{j}")
    os.makedirs(out, exist_ok=True)
    while not done(out):
        with open(os.path.join(out, "train.log"), "a") as log:
            subprocess.run([sys.executable, os.path.join(ROOT, "CODE", "methods", "train_ddpg_a8.py"),
                            "--config", os.path.join(HERE, f"default_M_lam{lam}.json"), "--out", out,
                            "--omega", "0.3", "--seed", str(j), "--minutes", "9"],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    m = json.load(open(os.path.join(out, "meta.json")))
    return f"lam {lam} seed {j}: train {m['train_s']:.0f} s, converged_at {m['converged_at']}, stopped {m['stopped']}"


if __name__ == "__main__":
    jobs = [(lam, j) for j in range(3) for lam in LAMS]
    t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        for r in ex.map(lambda a: job(*a), jobs):
            print(f"{r}  [{(time.time()-t0)/60:.1f} min]", flush=True)
