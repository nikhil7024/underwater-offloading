"""Day 7 – Experiment S5 (RQ3; EXPERIMENTS.md §5; STUDY_PLAN §2): AUV propulsion/hover/hotel energy OFF vs ON.
"ON" = the S1 runs (RESULTS/S1/, default_M.json, seeds 1000–1019) – reused, not re-run.
"OFF" = the same scenario, seeds and method parameters with energy switches propulsion = hover = hotel = False
(models.energy.EnergySwitches.no_auv_motion(); config override energy.switches). The switches change accounting only,
so every decision must be identical to S1 – checked in stats_S5.py (success, delay, targets per task).
M7: the default setting, so no retraining: the 3 S1 actors (omega_0.3, _s1, _s2), mean over actors per seed.
Saved per run: RESULTS/S5/<M#>/seed<k>/ (M7: RESULTS/S5/M7/actor_s<j>/seed<k>/) = config.json, summary.json, tasks.csv;
RESULTS/S5/config_S5_off.json and RESULTS/S5/run_manifest.json.
Run: python3 CODE/experiments/run_S5.py   then   python3 CODE/experiments/stats_S5.py
"""
import datetime
import json
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import sim  # noqa: E402
from run_S1 import METHODS, M7_ACTORS, SEEDS, code_hash  # noqa: E402  (same methods, parameters, actors, seeds as S1)
from methods.ddpg_a8 import A8DDPG  # noqa: E402

OUT = os.path.join(ROOT, "RESULTS", "S5")
OFF = {"energy": {"switches": {"propulsion": False, "hover": False, "hotel": False}}}


def main():
    cfg = sim.load_config(os.path.join(HERE, "default_M.json"), overrides=OFF)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "config_S5_off.json"), "w") as f:
        json.dump({k: v for k, v in cfg.items() if k != "_config_dir"}, f, indent=2, default=str)
    s1_man = json.load(open(os.path.join(ROOT, "RESULTS", "S1", "run_manifest.json")))
    manifest = dict(experiment="S5", date=datetime.datetime.now().isoformat(timespec="seconds"),
                    on="RESULTS/S1 (reused)", s1_code_hash=s1_man["code_hash"], s1_config_hash=s1_man["config_hash"],
                    off_override=OFF, config_hash_off=cfg["_config_hash"], code_hash=code_hash(), seeds=SEEDS,
                    params=s1_man["params"], machine=platform.platform(), python=platform.python_version(),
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
