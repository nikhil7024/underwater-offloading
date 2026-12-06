"""Tests for M5 (A2 MCMF) and M6 (Lyapunov DPP) on the hand 3-node scenario (STUDY_PLAN Days 4–5, 3 Dec 2026).

Run:  python3 CODE/tests/test_methods_m5_m6.py      Output: CODE/tests/test_methods_m5_m6_output.txt

HAND GEOMETRY (x, y, depth m): node0 (0,0,180), node1 (1980,0,180), node2 (990,500,180); AUV (990,0,190);
buoy (990,0,0).  Z = 2e5 bit, c_b = 1e4 -> C = 2e9 cycle; all tasks in slot 0.
  TX = 2e5/13900 = 14.388489 s (every link runs at the 13.9 kbit/s cap)
  node0/node1 -> AUV  990.0505 m  2.8 W  prop 0.660034 s     node2 -> AUV 500.1 m  prop 0.333400 s
  node0/node1 -> buoy sqrt(990^2+180^2) = 1006.2306 m > 1000 m -> 8 W tier, prop 0.670820 s
  node2 -> buoy       sqrt(500^2+180^2) =  531.4132 m           -> 2.8 W,       prop 0.354275 s
  CPU: local 2e9/60e6 = 33.333333 s (0.1584 W -> 5.28 J); AUV 1.333333 s (0.45 J); buoy 0.384615 s (5.408 J)
  Energy per route (J): local 5.28; AUV 2.8TX+0.8TX+0.45 = 52.248561; buoy direct from node0 8TX+0.8TX+5.408 =
  132.026705 (node_tx 8 W because of the 8 W tier).
M5 single task (node0), A = 1 (only candidate on each server), cost = α·delay + (1−α)·energy:
           local                    AUV                                   buoy direct
  delay    33.333333                TX+0.660034+1.333333 = 16.381856      TX+0.670820+0.384615 = 15.443924
  α=0.5    19.306667                34.315208                             73.735315        -> local
  α=0.9    30.528000                19.968527                             27.102202        -> AUV
  α=1.0    33.333333                16.381856                             15.443924        -> buoy direct
M6 three tasks, cost = V·delay + Σ Q_r·w_r + Σ Z_j·e_j (derivation of every number in the comments of each test).
"""
import itertools
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import sim  # noqa: E402
from methods.a2_mcmf import A2MCMF  # noqa: E402
from methods.lyapunov import LyapunovDPP  # noqa: E402
from methods.mcmf import MinCostFlow  # noqa: E402

TX = 2e5 / 13900.0
ROWS = []


def row(item, hand, simv, ok):
    ROWS.append((item, hand, simv, ok))
    assert ok, f"{item}: hand {hand} vs {simv}"


def hand_scenario(tasks=((0, 0, 2e5), (0, 1, 2e5), (0, 2, 2e5))):
    cfg = sim.load_config(None, {"nodes": 3, "auvs": 1, "cycles_per_bit": 1e4})
    sc = sim.explicit(cfg, [(0, 0, 180), (1980, 0, 180), (990, 500, 180)], [(990, 0, 190)], (990, 0, 0),
                      list(tasks))
    return cfg, sc


def label(a):
    if a.target == "local":
        return "local"
    if a.target == "auv":
        return "auv"
    return f"{a.target}-{a.via}"


# ================================================================== MCMF solver
def test_mcmf_solver_beats_greedy():
    """2 tasks, 2 servers with capacity 1, costs [[1, 2], [1, 5]]: optimum 2 + 1 = 3 (task0->s1, task1->s0);
    greedy (task0 takes its cheapest s0) would give 1 + 5 = 6. Needs a residual (negative) edge to find."""
    g = MinCostFlow(6)
    S, T = 0, 5
    g.add_edge(S, 1, 1, 0); g.add_edge(S, 2, 1, 0)
    e = {(0, 0): g.add_edge(1, 3, 1, 1), (0, 1): g.add_edge(1, 4, 1, 2),
         (1, 0): g.add_edge(2, 3, 1, 1), (1, 1): g.add_edge(2, 4, 1, 5)}
    g.add_edge(3, T, 1, 0); g.add_edge(4, T, 1, 0)
    f, c = g.run(S, T)
    row("MCMF toy: flow", 2, f, f == 2)
    row("MCMF toy: cost", 3.0, c, abs(c - 3.0) < 1e-12)
    row("MCMF toy: task0 -> s1, task1 -> s0", True, g.flow(e[(0, 1)]) == 1 and g.flow(e[(1, 0)]) == 1,
        g.flow(e[(0, 1)]) == 1 and g.flow(e[(1, 0)]) == 1)


# ================================================================== M5 hand decisions
def test_m5_single_task_alpha_regimes():
    hand = {0.5: ("local", 19.306667), 0.9: ("auv", 19.968527), 1.0: ("buoy-direct", 15.443924),
            0.0: ("local", 5.28)}
    for alpha, (exp, cost) in hand.items():
        cfg, sc = hand_scenario(tasks=((0, 0, 2e5),))
        m = A2MCMF(alpha=alpha, n_init=5, seed=1)
        r = sim.run(cfg, sc, m)
        got = label(m.log[0]["opts"][0][m.log[0]["draws"][0]["choice"][0]][2])
        row(f"M5 single task α={alpha}: decision", exp, got, got == exp)
        sep = m.log[0]["draws"][0]["separable_cost"]
        row(f"M5 single task α={alpha}: edge cost", cost, round(sep, 6), abs(sep - cost) < 1e-5)
        row(f"M5 single task α={alpha}: simulator target", exp,
            r.tasks[0]["target"] + ("" if r.tasks[0]["target"] in ("local", "auv") else "-direct"),
            (r.tasks[0]["target"] + ("" if r.tasks[0]["target"] in ("local", "auv") else "-direct")) == exp)


def test_m5_mcmf_equals_brute_force_per_draw():
    """For every random share draw, the MCMF solution equals brute force over the same (separable) edge costs."""
    for alpha in (0.5, 0.9, 1.0):
        cfg, sc = hand_scenario()
        m = A2MCMF(alpha=alpha, n_init=8, seed=3)
        sim.run(cfg, sc, m)
        lg = m.log[0]
        terms = lg["terms"]
        worst = 0.0
        for d in lg["draws"]:
            best = math.inf
            for combo in itertools.product(*[range(len(t)) for t in terms]):
                c = 0.0
                for i, o in enumerate(combo):
                    k, x = terms[i][o]
                    if k is None:
                        c += alpha * x["d"] + (1 - alpha) * x["e"]
                    else:
                        A = d["shares"][(i, k)]
                        c += (alpha * x["d_t"] + (1 - alpha) * x["e_t"]
                              + (alpha * x["d_o"] + (1 - alpha) * x["e_o"]) / A + alpha * x["w_o"])
                best = min(best, c)
            worst = max(worst, abs(best - d["separable_cost"]))
        row(f"M5 α={alpha}: max |MCMF − brute force| over 8 draws (separable cost)", 0.0, worst, worst < 1e-9)


def test_m5_heuristic_vs_brute_force_objective():
    """The heuristic's best draw vs exhaustive search over all 3^3 route combinations, same FCFS objective.
    The heuristic is allowed to be worse (it is a heuristic, as in A2) – the gap is reported, never hidden."""
    for alpha in (0.5, 0.9, 1.0):
        cfg, sc = hand_scenario()
        m = A2MCMF(alpha=alpha, n_init=10, seed=3)
        cap = {}

        class Wrap(A2MCMF):
            def decide(self, state):
                out = super().decide(state)
                if state.new_tasks:
                    cap["bf"] = self.brute_force(state, list(state.new_tasks))
                return out
        w = Wrap(alpha=alpha, n_init=10, seed=3)
        sim.run(cfg, sc, w)
        heur, (opt, combo) = w.log[0]["best"], cap["bf"]
        gap = (heur - opt) / opt * 100
        row(f"M5 α={alpha}: heuristic objective vs brute-force optimum (gap %)",
            f"opt {opt:.4f} {[label(a) for a in combo]}", f"{heur:.4f} (gap {gap:.2f} %)", heur >= opt - 1e-9)


# ================================================================== M6 hand decisions
def run_m6(**kw):
    cfg, sc = hand_scenario()
    m = LyapunovDPP(**kw)
    r = sim.run(cfg, sc, m)
    return m, r


def test_m6_V100():
    """V = 100, Z = 0. node0: empty queues -> min delay: buoy-direct 15.444 < AUV 16.382 < cloud-direct 17.108.
    node1: AUV 100·16.382 = 1638.2 (queues empty) vs buoy-direct 100·29.832 + 14.388·14.388 + 15.444·0.3846 =
    3196.2 -> AUV. node2: buoy-direct 100·29.516 + 207.0 + 5.9 = 3164.6 < cloud-direct 3325.0 < local 3333.3 <
    AUV 100·30.444 + 207.0 + 16.382·1.333 = 3273.3 -> buoy-direct."""
    m, r = run_m6(V=100.0)
    got = [label(d["assignment"]) for d in m.decisions]
    row("M6 V=100 decisions", ["buoy-direct", "auv", "buoy-direct"], got, got == ["buoy-direct", "auv", "buoy-direct"])
    row("M6 V=100 node2 cost", 3164.6, round(m.decisions[2]["cost"], 1), abs(m.decisions[2]["cost"] - 3164.6) < 0.1)
    # estimates of slot 0 equal the simulator's delays (empty system, no in-flight work)
    for d, t in zip(m.decisions, r.tasks):
        row(f"M6 V=100 task {t['id']} est. delay = simulated delay", round(d["delay"], 6), round(t["delay_s"], 6),
            abs(d["delay"] - t["delay_s"]) < 1e-6)


def test_m6_V1():
    """V = 1: node0 buoy-direct (15.444); node1 AUV (16.382 vs buoy-direct 29.832 + 207.0 + 5.9 = 242.8);
    node2 local 33.333 (buoy-direct 242.5, cloud-direct 238.2, AUV 259.1): the drift terms now dominate."""
    m, _ = run_m6(V=1.0)
    got = [label(d["assignment"]) for d in m.decisions]
    row("M6 V=1 decisions", ["buoy-direct", "auv", "local"], got, got == ["buoy-direct", "auv", "local"])


def test_m6_energy_queue_steers_away_from_auv():
    """Z_AUV = 1e6 at start, V = 100: any route that touches the AUV costs ≥ 1e6·11.96 J. node0 buoy-direct;
    node1 buoy-direct (3196.2 < local 3333.3); node2 local (buoy-direct 100·43.904 + 28.777·14.388 + 29.832·0.3846
    = 4815.9; cloud-direct 4970.9)."""
    m, _ = run_m6(V=100.0, z0=1e6)
    got = [label(d["assignment"]) for d in m.decisions]
    row("M6 V=100, Z0=1e6 decisions", ["buoy-direct", "buoy-direct", "local"], got,
        got == ["buoy-direct", "buoy-direct", "local"])


def test_m6_virtual_queue_update():
    """Tight budget Ē = 200 J/slot (mission = 2.16e6·15/200 = 162 000 s). V = 1: slot 0 books one AUV task
    (auv_rx 0.8·TX = 11.510791 J + compute 0.45 J). c = hover 15 W·15 s = 225 J + 11.960791 J.
    Z(1) = max(0 + 236.960791 − 200, 0) = 36.960791 J; Z(2) = max(36.960791 + 225 − 200, 0) = 61.960791 J."""
    m, _ = run_m6(V=1.0, mission_s=2.16e6 * 15 / 200)
    row("M6 Ē [J/slot]", 200.0, round(m.e_bar, 9), abs(m.e_bar - 200.0) < 1e-9)
    row("M6 Z after slot 0 [J]", 36.960791, round(float(m.z_history[1][0]), 6),
        abs(m.z_history[1][0] - (225 + 0.8 * TX + 0.45 - 200)) < 1e-9)
    row("M6 Z after slot 1 [J]", 61.960791, round(float(m.z_history[2][0]), 6),
        abs(m.z_history[2][0] - (225 + 0.8 * TX + 0.45 - 200 + 25)) < 1e-9)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{'item':<70}{'hand':>44}  {'code':<44} ok")
    for item, h, s, ok in ROWS:
        print(f"{item:<70}{str(h):>44}  {str(s):<44} {'yes' if ok else 'NO'}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
