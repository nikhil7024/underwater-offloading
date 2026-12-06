"""D6.1 fidelity checks for M5 and M6 (3 Dec 2026). VALIDATION-type seeds only (not results).

M5 – A2 reports for its MCMF heuristic (HEU) an Exceed_ratio (heuristic cost / optimal cost) of 1.13–1.22 on its
optimal test sets, 1.22 on gt3s6u (3 servers, 6 users) [VERIFIED: A2, Table I, p.10275; read from
NOTES/figure_readings/A2_p10275_tableI.png]. A2's instance generator is not in the paper, so the check is made at
A2's scale in OUR cost model: 3 AUV servers + the buoy, 6 nodes with one task each (MSMU sizes), random positions in
the default-density square; ratio = heuristic objective / exhaustive optimum over all 5^6 = 15 625 route combinations,
both with M5's own FCFS objective. 100 instances (seeds 0–99), alpha 0.5 and 0.9, n_init 10.

M6 – A12 proves an [O(1/V), O(V)] trade-off: the time-average penalty approaches its optimum as O(1/V) while the
queue backlog grows as O(V) (A12 §IV; same structure in Q-TOP Theorem 2). Check in our default scenario, validation
seeds 0–4: time-average total backlog (sum of remaining work over all resources, seconds, at each slot start of the
arrival slots 0–9) and mean estimated task delay (the penalty term), for V from 0.01 to 1e4.

Run: python3 CODE/experiments/home_checks_m5_m6.py   ->  RESULTS/home_checks/m5_m6.txt
"""
import itertools
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
import sim  # noqa: E402
from methods.a2_mcmf import A2MCMF  # noqa: E402
from methods.common import estimate_finish, free_times  # noqa: E402
from methods.lyapunov import LyapunovDPP  # noqa: E402
from sim.scenario import task_size_pool  # noqa: E402

OUT = os.path.join(ROOT, "RESULTS", "home_checks")


def m5_instance(cfg, seed, pool):
    rng = np.random.default_rng(seed)
    side = math.sqrt(3 * math.pi * cfg["r_cell_m"] ** 2)
    from sim.scenario import place_auvs
    auv = np.c_[place_auvs(3, side, cfg["auv_layout_seed"]), np.full(3, cfg["z_auv_m"])]
    nodes = np.c_[rng.uniform(0, side, (6, 2)), np.full(6, cfg["z_node_m"])]
    tasks = [(0, n, float(rng.choice(pool))) for n in range(6)]
    return sim.explicit(cfg, nodes, auv, (side / 2, side / 2, 0.0), tasks)


class Probe(A2MCMF):
    def decide(self, state):
        out = super().decide(state)
        if state.new_tasks:
            tasks = list(state.new_tasks)
            opts = [[a for _, a in self.candidates(state, t)] for t in tasks]
            plans = [[state.plan(t, a) for a in o] for t, o in zip(tasks, opts)]
            energy = [[None if p is None else sum(sum(s.energy_j.values()) for b in p for s in b) for p in pl]
                      for pl in plans]
            best = math.inf
            for combo in itertools.product(*[range(len(o)) for o in opts]):
                if any(plans[i][k] is None for i, k in enumerate(combo)):
                    continue
                free = free_times(state)
                tot = 0.0
                for i, k in enumerate(combo):
                    fin, upd = estimate_finish(state, plans[i][k], free)
                    free.update(upd)
                    tot += self.alpha * (fin - tasks[i].arrival_s) + (1 - self.alpha) * energy[i][k]
                    if tot >= best:
                        break
                best = min(best, tot)
            self.result = (self.log[-1]["best"], best)
        return out


def check_m5(lines):
    cfg = sim.load_config(os.path.join(HERE, "default_M.json"), {"nodes": 6, "auvs": 3})
    pool = task_size_pool(cfg)
    lines.append("M5 – heuristic / exhaustive optimum, 6 tasks, 3 AUVs + buoy, 100 instances")
    for alpha in (0.5, 0.9):
        ratios = []
        for seed in range(100):
            m = Probe(alpha=alpha, n_init=10, seed=0)
            sim.run(cfg, m5_instance(cfg, seed, pool), m)
            h, opt = m.result
            ratios.append(h / opt)
        r = np.array(ratios)
        lines.append(f"  alpha {alpha}: mean {r.mean():.4f}, median {np.median(r):.4f}, max {r.max():.4f}, "
                     f"share optimal (ratio < 1.0001) {np.mean(r < 1.0001)*100:.0f} %")
    lines.append("  A2 Table I (its own instances): HEU 1.13–1.22; gt3s6u 1.22")


class BacklogProbe(LyapunovDPP):
    def decide(self, state):
        if state.slot < 10:
            self.backlog.append(sum(w for _, w in state.backlog.values()))
        return super().decide(state)

    def reset(self, scenario, cfg):
        super().reset(scenario, cfg)
        self.backlog = []


def check_m6(lines):
    cfg = sim.load_config(os.path.join(HERE, "default_M.json"))
    scen = {s: sim.generate(cfg, s) for s in range(5)}
    lines.append("\nM6 – V trend, default scenario, seeds 0–4")
    lines.append(f"  {'V':>8} {'avg total backlog [s]':>22} {'mean est. delay [s]':>20} {'success':>8}")
    for V in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 1e4):
        bl, dl, sr = [], [], []
        for s in range(5):
            m = BacklogProbe(V=V)
            r = sim.run(cfg, scen[s], m)
            bl.append(np.mean(m.backlog))
            dl.append(np.mean([d["delay"] for d in m.decisions]))
            sr.append(r.summary()["success_rate"])
        lines.append(f"  {V:>8g} {np.mean(bl):>22.1f} {np.mean(dl):>20.2f} {np.mean(sr)*100:>7.1f}%")
    lines.append("  A12 / Q-TOP theory: penalty (delay) falls towards its optimum as O(1/V); backlog grows as O(V)")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    lines = [__doc__]
    which = sys.argv[1:] or ["m5", "m6"]
    if "m6" in which:
        check_m6(lines)
    if "m5" in which:
        check_m5(lines)
    txt = "\n".join(lines)
    with open(os.path.join(OUT, "m5_m6_" + "_".join(which) + ".txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)
