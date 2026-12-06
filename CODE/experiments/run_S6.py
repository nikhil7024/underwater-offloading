"""Experiment S6 – link realism (added 6 Dec 2026 at the guide's request; STUDY_PLAN §5; PARAMETERS §F).
Link levels (models/impairment.py), the only change from S2:
  L0 ideal link (no impairment; = S2 at the same lambda)
  L1 shadowing (sigma 2 dB) + noise-limited packet errors with retransmission
  L2 L1 + co-channel interference between cells, processing gain G = 10 dB
  L3 L1 + co-channel interference, G = 0 dB (worst case)
Loads lambda in {0.4, 1.0, 1.4}; methods M1-M6, M3all and M7; EVALUATION seeds 1000-1019 (20).
Methods are NOT changed: every method plans with (or was trained on) the ideal link, so S6 measures how its decisions
hold up on impaired links. M7 = the S2 actors trained on the ideal link at the same lambda (no retraining; rule fixed
before the runs), mean over its 3 actors.
Saved per run: RESULTS/S6/<level>_lam<l>/<M#>/seed<k>/ (M7: .../M7/actor_s<j>/seed<k>/) = config.json, summary.json
(with "link" statistics for L1-L3), tasks.csv; RESULTS/S6/run_manifest.json.
Run: python3 CODE/experiments/run_S6.py   then   python3 CODE/experiments/stats_S6.py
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
from methods.ddpg_a8 import A8DDPG  # noqa: E402
from run_S2 import METHODS, code_hash, file_hash, m7_actors  # noqa: E402  (same methods and parameters as S2)

LEVELS = {"L0": None,
          "L1": {"shadowing": True},
          "L2": {"shadowing": True, "interference": True, "gain_db": 10.0},
          "L3": {"shadowing": True, "interference": True, "gain_db": 0.0}}
LAMBDAS = [0.4, 1.0, 1.4]
SEEDS = list(range(1000, 1020))
OUT = os.path.join(ROOT, "RESULTS", "S6")


def main(only=None):
    import numpy
    os.makedirs(OUT, exist_ok=True)
    man = dict(experiment="S6", date=datetime.datetime.now().isoformat(timespec="seconds"), levels=LEVELS,
               lambdas=LAMBDAS, seeds=SEEDS, code_hash=code_hash(),
               params={m: p for m, (p, _) in METHODS.items()} | {"M7": {"omega": 0.3, "state": "a8+cycles",
                                                                        "trained_on": "ideal link (S2 actors)"}},
               machine=platform.platform(), python=platform.python_version(), numpy=numpy.__version__,
               config_hash={}, m7_actors={})
    for lev, ic in LEVELS.items():
        for lam in LAMBDAS:
            tag = f"{lev}_lam{lam:.1f}"
            if only and tag not in only:
                continue
            ov = {"lambda_per_node_per_slot": lam} | ({"impairment": ic} if ic else {})
            cfg = sim.load_config(os.path.join(HERE, "default_M.json"), overrides=ov)
            man["config_hash"][tag] = cfg["_config_hash"]
            actors = m7_actors(lam)
            man["m7_actors"][tag] = dict(paths=[os.path.relpath(p, ROOT) for p in actors], hash=file_hash(actors))
            d = os.path.join(OUT, tag)
            t0 = time.time()
            for s in SEEDS:
                sc = sim.generate(cfg, s)
                for m, (_, make) in METHODS.items():
                    sim.run(cfg, sc, make()).save(os.path.join(d, m, f"seed{s}"))
                for j, p in enumerate(actors):
                    sim.run(cfg, sc, A8DDPG(p, omega=0.3)).save(os.path.join(d, "M7", f"actor_s{j}", f"seed{s}"))
            print(f"{tag}: done ({time.time() - t0:.1f} s)", flush=True)
    with open(os.path.join(OUT, "run_manifest.json"), "w") as f:
        json.dump(man, f, indent=2)


if __name__ == "__main__":
    main(only=sys.argv[1:] or None)
