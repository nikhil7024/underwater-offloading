"""Day 7 – Experiment S1 (EXPERIMENTS.md §1, §5; STUDY_PLAN §5): default scenario M (= the λ 1.0 point of S2),
methods M1–M7, EVALUATION seeds 1000–1019 (20). Method parameters fixed from tuning, not re-tuned:
  M4 eta = 5.8e4, M5 alpha = 0.9 (n_init 10, seed 0 as in tune.py), M6 V = 1000   (RESULTS/tuning/chosen.json)
  M7 omega = 0.3, A8 state layout + cycles (no backlog), evaluated as the mean of 3 training seeds
     (RESULTS/M7_training/omega_0.3, omega_0.3_s1, omega_0.3_s2) – rule in RESULTS/tuning/m7_seeds.txt
     (chosen.json still lists the backlog layout; m7_seeds.py's rule, written before its runs, supersedes it – LOG Day 6d).
Saved per run: RESULTS/S1/<M#>/seed<k>/ (M7: RESULTS/S1/M7/actor_s<j>/seed<k>/) = config.json, summary.json, tasks.csv,
plus RESULTS/S1/run_manifest.json (code hash, date, seeds, parameters, machine).
Run: python3 CODE/experiments/run_S1.py   then   python3 CODE/experiments/stats_S1.py
"""
import datetime
import hashlib
import json
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
import sim  # noqa: E402
from methods import A14TierRule, A2MCMF, GreedyMinDelay, GreedyMinDelayAll, LocalOnly, LyapunovDPP, NearestAUV  # noqa: E402
from methods.ddpg_a8 import A8DDPG  # noqa: E402

SEEDS = list(range(1000, 1020))
OUT = os.path.join(ROOT, "RESULTS", "S1")
TR = os.path.join(ROOT, "RESULTS", "M7_training")
M7_ACTORS = [os.path.join(TR, d, "actor.npz") for d in ("omega_0.3", "omega_0.3_s1", "omega_0.3_s2")]
METHODS = {
    "M1": ({}, lambda: LocalOnly()),
    "M2": ({}, lambda: NearestAUV()),
    "M3": ({}, lambda: GreedyMinDelay()),
    "M3all": ({}, lambda: GreedyMinDelayAll()),   # review_1 #1 (4 Dec): greedy over any AUV = M6's route set
    "M4": ({"eta": 5.8e4}, lambda: A14TierRule(eta=5.8e4)),
    "M5": ({"alpha": 0.9, "n_init": 10, "seed": 0}, lambda: A2MCMF(alpha=0.9, n_init=10, seed=0)),
    "M6": ({"V": 1000.0}, lambda: LyapunovDPP(V=1000.0)),
}


def code_hash():
    h = hashlib.sha256()
    for sub in ("models", "sim", "methods"):
        d = os.path.join(ROOT, "CODE", sub)
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".py"):
                with open(os.path.join(d, fn), "rb") as f:
                    h.update(fn.encode() + f.read())
    for p in M7_ACTORS:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


def main():
    cfg = sim.load_config(os.path.join(HERE, "default_M.json"))
    os.makedirs(OUT, exist_ok=True)
    manifest = dict(experiment="S1", date=datetime.datetime.now().isoformat(timespec="seconds"),
                    config_hash=cfg["_config_hash"], code_hash=code_hash(), seeds=SEEDS,
                    params={m: p for m, (p, _) in METHODS.items()} | {"M7": {"omega": 0.3, "state": "a8+cycles",
                            "actors": [os.path.relpath(p, ROOT) for p in M7_ACTORS]}},
                    machine=platform.platform(), python=platform.python_version(),
                    numpy=__import__('numpy').__version__)
    with open(os.path.join(OUT, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    for s in SEEDS:
        sc = sim.generate(cfg, s)
        t0 = time.time()
        for m, (_, make) in METHODS.items():
            sim.run(cfg, sc, make()).save(os.path.join(OUT, m, f"seed{s}"))
        for j, p in enumerate(M7_ACTORS):
            sim.run(cfg, sc, A8DDPG(p, omega=0.3)).save(os.path.join(OUT, "M7", f"actor_s{j}", f"seed{s}"))
        print(f"seed {s} done ({time.time()-t0:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
