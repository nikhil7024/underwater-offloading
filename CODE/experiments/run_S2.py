"""Day 7 – Experiment S2 (primary; EXPERIMENTS.md §1, §5; STUDY_PLAN §5): load sweep on default scenario M,
lambda in {0.1, 0.4, 0.8, 1.0, 1.2, 1.4, 1.6} tasks/node/slot (only this key changes), methods M1–M7,
EVALUATION seeds 1000–1019 (20). Method parameters fixed from tuning, not re-tuned (same as run_S1.py):
  M4 eta = 5.8e4, M5 alpha = 0.9 (n_init 10, seed 0), M6 V = 1000, M7 omega = 0.3, A8 state + cycles.
M7 (EXPERIMENTS §5): at lambda 1.0 the 3 default actors (RESULTS/M7_training/omega_0.3, _s1, _s2); at every other
lambda it must be RETRAINED with 3 training seeds -> actors expected at RESULTS/M7_training/S2_lam<l>_s<j>/actor.npz.
A lambda whose 3 actors do not all exist yet is SKIPPED for M7 and listed in run_manifest.json ("m7_missing");
M7 is never evaluated at a lambda with an actor trained at another lambda.
Saved per run: RESULTS/S2/lam<l>/<M#>/seed<k>/ (M7: .../M7/actor_s<j>/seed<k>/) = config.json, summary.json, tasks.csv;
RESULTS/S2/lam<l>/config_lam<l>.json (the full config used) and RESULTS/S2/run_manifest.json.
Run: python3 CODE/experiments/run_S2.py [--m7-only]   then   python3 CODE/experiments/stats_S2.py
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

LAMBDAS = [0.1, 0.4, 0.8, 1.0, 1.2, 1.4, 1.6]
SEEDS = list(range(1000, 1020))
OUT = os.path.join(ROOT, "RESULTS", "S2")
TR = os.path.join(ROOT, "RESULTS", "M7_training")
METHODS = {
    "M1": ({}, lambda: LocalOnly()),
    "M2": ({}, lambda: NearestAUV()),
    "M3": ({}, lambda: GreedyMinDelay()),
    "M3all": ({}, lambda: GreedyMinDelayAll()),   # review_1 #1 (4 Dec): greedy over any AUV = M6's route set
    "M4": ({"eta": 5.8e4}, lambda: A14TierRule(eta=5.8e4)),
    "M5": ({"alpha": 0.9, "n_init": 10, "seed": 0}, lambda: A2MCMF(alpha=0.9, n_init=10, seed=0)),
    "M6": ({"V": 1000.0}, lambda: LyapunovDPP(V=1000.0)),
}


def lam_tag(lam):
    return f"{lam:.1f}"


def m7_actors(lam):
    if abs(lam - 1.0) < 1e-12:
        return [os.path.join(TR, d, "actor.npz") for d in ("omega_0.3", "omega_0.3_s1", "omega_0.3_s2")]
    return [os.path.join(TR, f"S2_lam{lam_tag(lam)}_s{j}", "actor.npz") for j in range(3)]


def file_hash(paths):
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


def code_hash():
    paths = []
    for sub in ("models", "sim", "methods"):
        d = os.path.join(ROOT, "CODE", sub)
        paths += [os.path.join(d, fn) for fn in sorted(os.listdir(d)) if fn.endswith(".py")]
    return file_hash(paths)


def main(m7_only=False):
    os.makedirs(OUT, exist_ok=True)
    mpath = os.path.join(OUT, "run_manifest.json")
    manifest = json.load(open(mpath)) if (m7_only and os.path.exists(mpath)) else {}
    manifest.update(experiment="S2", seeds=SEEDS, lambdas=LAMBDAS, code_hash=code_hash(),
                    params={m: p for m, (p, _) in METHODS.items()} | {"M7": {"omega": 0.3, "state": "a8+cycles"}},
                    )
    manifest.pop("machine", None), manifest.pop("python", None)   # audit #11: kept per part below
    import numpy, scipy
    manifest.setdefault("runs", []).append(dict(date=datetime.datetime.now().isoformat(timespec="seconds"),
                                                part="M7 only" if m7_only else "M1-M6 + available M7",
                                                machine=platform.platform(), python=platform.python_version(),
                                                numpy=numpy.__version__, scipy=scipy.__version__))
    manifest["config_hash"] = manifest.get("config_hash", {})
    manifest["m7_actors"], manifest["m7_missing"] = manifest.get("m7_actors", {}), []
    for lam in LAMBDAS:
        tag = lam_tag(lam)
        d = os.path.join(OUT, f"lam{tag}")
        cfg = sim.load_config(os.path.join(HERE, "default_M.json"), overrides={"lambda_per_node_per_slot": lam})
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"config_lam{tag}.json"), "w") as f:
            json.dump({k: v for k, v in cfg.items() if not k.startswith("_config_dir")}, f, indent=2, default=str)
        manifest["config_hash"][tag] = cfg["_config_hash"]
        actors = m7_actors(lam)
        have_m7 = all(os.path.exists(p) for p in actors)
        if have_m7:
            manifest["m7_actors"][tag] = dict(paths=[os.path.relpath(p, ROOT) for p in actors], hash=file_hash(actors))
        else:
            manifest["m7_missing"].append(tag)
        t0 = time.time()
        for s in SEEDS:
            sc = sim.generate(cfg, s)
            if not m7_only:
                for m, (_, make) in METHODS.items():
                    sim.run(cfg, sc, make()).save(os.path.join(d, m, f"seed{s}"))
            if have_m7:
                for j, p in enumerate(actors):
                    sim.run(cfg, sc, A8DDPG(p, omega=0.3)).save(os.path.join(d, "M7", f"actor_s{j}", f"seed{s}"))
        print(f"lambda {tag}: done ({time.time()-t0:.1f} s), M7 {'yes' if have_m7 else 'MISSING actors'}", flush=True)
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main(m7_only="--m7-only" in sys.argv)
