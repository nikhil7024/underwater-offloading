"""Review 2 (6 Dec 2026) sensitivity runs for S6, all at lambda 1.0, EVALUATION seeds 1000-1019, methods M3, M3all,
M5, M6 (same parameters as S2/S6). Nothing else differs from run_S6.py.
  N1 retry limit: L2 and L3 with at most R retries per packet, R in {1, 3} [D1, p. 6 tests 0, 1 and 3 retries per acoustic leg; per packet here]; a packet
     that fails all 1 + R tries ends the stage, frees the modem and fails the task (models/impairment.py).
  N3 processing gain: L2 settings (shadowing + interference, unlimited ARQ) with G = 20 and 30 dB; G = 0 and 10 dB
     are L3 and L2 of run_S6.py (identical configs, so they are read from RESULTS/S6, not re-run).
Saved per run: RESULTS/S6_review2/<tag>/<M#>/seed<k>/ ; RESULTS/S6_review2/run_manifest.json.
Run: python3 CODE/experiments/run_S6_review2.py [tags]   then   python3 CODE/experiments/stats_S6_review2.py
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
from run_S2 import METHODS, code_hash  # noqa: E402
from run_S6 import LEVELS, SEEDS  # noqa: E402

LAM = 1.0
METH = ["M3", "M3all", "M5", "M6"]
RUNS = {f"{lev}_R{r}": LEVELS[lev] | {"max_retries": r} for lev in ("L2", "L3") for r in (1, 3)}
RUNS |= {f"G{g}": {"shadowing": True, "interference": True, "gain_db": float(g)} for g in (20, 30)}
OUT = os.path.join(ROOT, "RESULTS", "S6_review2")


def main(only=None):
    import numpy
    os.makedirs(OUT, exist_ok=True)
    mp = os.path.join(OUT, "run_manifest.json")
    man = json.load(open(mp)) if os.path.exists(mp) else dict(experiment="S6_review2", runs={}, config_hash={})
    man.update(date=datetime.datetime.now().isoformat(timespec="seconds"), lam=LAM, seeds=SEEDS, methods=METH,
               code_hash=code_hash(), machine=platform.platform(), python=platform.python_version(),
               numpy=numpy.__version__)
    for tag, ic in RUNS.items():
        if only and tag not in only:
            continue
        cfg = sim.load_config(os.path.join(HERE, "default_M.json"),
                              overrides={"lambda_per_node_per_slot": LAM, "impairment": ic})
        man["runs"][tag], man["config_hash"][tag] = ic, cfg["_config_hash"]
        t0 = time.time()
        for s in SEEDS:
            sc = sim.generate(cfg, s)
            for m in METH:
                sim.run(cfg, sc, METHODS[m][1]()).save(os.path.join(OUT, tag, m, f"seed{s}"))
        print(f"{tag}: done ({time.time() - t0:.1f} s)", flush=True)
        json.dump(man, open(mp, "w"), indent=2)


if __name__ == "__main__":
    main(only=sys.argv[1:] or None)
