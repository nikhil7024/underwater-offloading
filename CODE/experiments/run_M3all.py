"""review_1 #1 (4 Dec 2026): add M3-all (greedy minimum-delay over ANY AUV, methods.greedy.GreedyMinDelayAll) to
S2, S3, S4 and S5 without re-running the other methods (they are deterministic and unchanged; their files stay).
S1 is re-run in full with run_S1.py (which now includes M3-all), so that all S1 decision times come from one session.
Same configs, seeds (1000-1019) and folder layout as run_S2/S3/S4/S5: RESULTS/<S#>/<setting>/M3all/seed<k>/.
Each experiment's run_manifest.json gets a "runs" entry (date, machine, code hash) and params["M3all"] = {}.
Run: python3 CODE/experiments/run_M3all.py   (after run_S1.py), then stats_S1.py ... stats_S5.py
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
from methods import GreedyMinDelayAll  # noqa: E402
from run_S2 import code_hash  # noqa: E402

SEEDS = list(range(1000, 1020))
OFF = {"energy": {"switches": {"propulsion": False, "hover": False, "hotel": False}}}   # = run_S5.OFF
SETTINGS = ([("S2", f"lam{l:.1f}", "default_M.json", {"lambda_per_node_per_slot": l})
             for l in (0.1, 0.4, 0.8, 1.0, 1.2, 1.4, 1.6)]
            + [("S3", f"scale{t}", f, None) for t, f in (("S", "default_M_scaleS.json"), ("M", "default_M.json"),
                                                         ("L", "default_M_scaleL.json"))]
            + [("S4", f"B{t}kHz", f, None) for t, f in (("2", "default_M_bw2.json"), ("10", "default_M_bw10.json"),
                                                        ("16", "default_M.json"))]
            + [("S5", "", "default_M.json", OFF)])


def main():
    import numpy
    done = {}
    for exp, sub, cfile, ov in SETTINGS:
        cfg = sim.load_config(os.path.join(HERE, cfile), overrides=ov) if ov else sim.load_config(os.path.join(HERE, cfile))
        d = os.path.join(ROOT, "RESULTS", exp, sub)
        t0 = time.time()
        for s in SEEDS:
            sim.run(cfg, sim.generate(cfg, s), GreedyMinDelayAll()).save(os.path.join(d, "M3all", f"seed{s}"))
        done.setdefault(exp, []).append(dict(setting=sub or "off", config_hash=cfg["_config_hash"]))
        print(f"{exp} {sub or 'off'}: M3all done ({time.time()-t0:.1f} s)", flush=True)
    for exp, rows in done.items():
        mp = os.path.join(ROOT, "RESULTS", exp, "run_manifest.json")
        man = json.load(open(mp))
        man.setdefault("params", {})["M3all"] = {}
        man.setdefault("runs", []).append(dict(date=datetime.datetime.now().isoformat(timespec="seconds"),
                                               part="M3all only (review_1 #1, run_M3all.py)", settings=rows,
                                               code_hash=code_hash(), machine=platform.platform(),
                                               python=platform.python_version(), numpy=numpy.__version__))
        with open(mp, "w") as f:
            json.dump(man, f, indent=2)


if __name__ == "__main__":
    main()
