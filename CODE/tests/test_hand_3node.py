"""Hand-checkable 3-node, 1-AUV, 1-buoy scenario for CODE/sim (STUDY_PLAN Day 3, 2026-12-03).

Run:  python3 CODE/tests/test_hand_3node.py      Output: CODE/tests/test_hand_3node_output.txt
Prints every hand value next to the simulator value. Every hand value below is literal arithmetic from the
constants in this docstring (no simulator or model code is used to compute the expected values).

GEOMETRY (x, y, depth in m)                     LINKS (EVO tier 2.8 W; SNR >> 10 dB, so rate = cap 13 900 bit/s)
  node 0  (0, 0, 180)     d to AUV = sqrt(990^2 + 10^2) = 990.0505 m   prop PNA = 990.0505/1500 = 0.6600337 s
  node 1  (1980, 0, 180)  d to AUV = 990.0505 m (same)
  node 2  (990, 500, 180) d to AUV = 500.1 m (used only for "nearest AUV"; node 2 computes locally)
  AUV 0   (990, 0, 190)   d to buoy = 190 m                            prop PAB = 190/1500 = 0.1266667 s
  buoy    (990, 0, 0)
CONSTANTS
  TX   = 2e5 bit / 13 900 bit/s = 14.388489 s        (every task below has Z = 2e5 bit, except task 5)
  c_b = 1e4 cycle/bit -> C = 2e9 cycle
  T_LOC = 2e9 / 60e6 = 33.333333 s    T_AUV = 2e9 / 1.5e9 = 1.333333 s    T_BUOY = 2e9 / 5.2e9 = 0.384615 s
  T_CLOUD = 2e9 / 50e9 = 0.04 s       T_SAT = 2e5 / 1e5 = 2 s             SAT_D = 2 x 1369.9 km / 3e8 m/s = 0.0091327 s
  deadline = arrival + 120 s; slot = 15 s
TASKS (ids follow the simulator's order: arrival time, then node)
  0: node 0, slot 0 (t=0),  -> AUV      1: node 1, slot 0, -> buoy (relay via AUV)    2: node 2, slot 0, -> local
  3: node 2, slot 1 (t=15), -> local    4: node 0, slot 2 (t=30), -> cloud            5: node 1, slot 3 (t=45),
     Z = 8e5 bit -> local (C = 8e9 cycle, 133.33 s > 120 s: must miss and be cut at its deadline 165 s)
TIMELINE OF THE SHARED AUV MODEM ("chan", 0) – one half-duplex queue for uploads and relays
  [0, TX]           task 0 upload
  [TX, 2TX]         task 1 upload (waited TX)
  [2TX+PNA, 3TX+PNA] task 1 relay to buoy (arrives 29.437 s, modem free since 28.777 s -> no wait)
  [3TX+PNA, 4TX+PNA] task 4 upload (arrived at 30 s, waited 3TX+PNA-30 = 13.825500 s behind the relay)
  [4TX+2PNA, 5TX+2PNA] task 4 relay
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import sim  # noqa: E402
from sim import Assignment, Method  # noqa: E402

TX = 2e5 / 13900.0
PNA = 990.0505 / 1500.0
PAB = 190.0 / 1500.0
T_LOC, T_AUV, T_BUOY, T_CLOUD = 2e9 / 60e6, 2e9 / 1.5e9, 2e9 / 5.2e9, 2e9 / 50e9
T_SAT, SAT_D = 2e5 / 1e5, 2 * 1369.9e3 / 3e8

ROUTE = {0: Assignment("auv", auv=0), 1: Assignment("buoy", auv=0), 2: Assignment("local"),
         3: Assignment("local"), 4: Assignment("cloud", auv=0), 5: Assignment("local")}

# ---- hand values per task: (formula text, value) ----
HAND = {
    0: dict(success=True, finish_s=("TX+PNA+T_AUV", TX + PNA + T_AUV),
            tx_s=("TX", TX), prop_s=("PNA", PNA), queue_s=("0", 0.0), compute_s=("T_AUV", T_AUV)),
    1: dict(success=True, finish_s=("3TX+PNA+PAB+T_BUOY", 3 * TX + PNA + PAB + T_BUOY),
            tx_s=("2TX (upload + relay)", 2 * TX), prop_s=("PNA+PAB", PNA + PAB),
            queue_s=("TX (behind task 0)", TX), compute_s=("T_BUOY", T_BUOY)),
    2: dict(success=True, finish_s=("T_LOC", T_LOC), tx_s=("0", 0.0), prop_s=("0", 0.0), queue_s=("0", 0.0),
            compute_s=("T_LOC", T_LOC)),
    3: dict(success=True, finish_s=("2 T_LOC", 2 * T_LOC), tx_s=("0", 0.0), prop_s=("0", 0.0),
            queue_s=("T_LOC-15 (behind task 2)", T_LOC - 15.0), compute_s=("T_LOC", T_LOC)),
    4: dict(success=True, finish_s=("5TX+2PNA+PAB+T_SAT+SAT_D+T_CLOUD", 5 * TX + 2 * PNA + PAB + T_SAT + SAT_D + T_CLOUD),
            tx_s=("2TX+T_SAT", 2 * TX + T_SAT), prop_s=("PNA+PAB+SAT_D", PNA + PAB + SAT_D),
            queue_s=("3TX+PNA-30 (behind task 1 relay)", 3 * TX + PNA - 30.0), compute_s=("T_CLOUD", T_CLOUD)),
    5: dict(success=False, fail_s=("45+120", 165.0), compute_s=("120 (cut at deadline)", 120.0),
            queue_s=("0", 0.0)),
}
ARRIVAL = {0: 0.0, 1: 0.0, 2: 0.0, 3: 15.0, 4: 30.0, 5: 45.0}
for k, h in HAND.items():
    if h["success"]:
        h["delay_s"] = (f"finish - {ARRIVAL[k]:g}", h["finish_s"][1] - ARRIVAL[k])

# ---- hand energy by component [J] ----
HAND_E = {
    "node_tx": ("3 uploads x 2.8 W x TX", 3 * 2.8 * TX),
    "auv_rx": ("3 uploads x 0.8 W x TX", 3 * 0.8 * TX),
    "auv_tx": ("2 relays x 2.8 W x TX", 2 * 2.8 * TX),
    "buoy_rx": ("2 relays x 0.8 W x TX", 2 * 0.8 * TX),
    "server_compute_auv": ("1e-28 x (1.5e9)^2 x 2e9", 1e-28 * 1.5e9 ** 2 * 2e9),
    "server_compute_buoy": ("1e-28 x (5.2e9)^2 x 2e9", 1e-28 * 5.2e9 ** 2 * 2e9),
    "server_compute_cloud": ("1e-28 x (5e10)^2 x 2e9", 1e-28 * 5e10 ** 2 * 2e9),
    "node_compute": ("0.1584 W x (T_LOC + T_LOC + 120 s)", 0.1584 * (2 * T_LOC + 120.0)),
    "node_listen": ("3 nodes x 0.005 W x 300 s", 3 * 0.005 * 300.0),
    "auv_hover": ("1 AUV x 15 W x 300 s", 1 * 15.0 * 300.0),
}
HAND_TOTAL = sum(v for _, v in HAND_E.values())

ROWS = []


def row(item, formula, hand, simv, tol):
    ok = (hand == simv) if isinstance(hand, bool) else abs(hand - simv) <= tol
    ROWS.append((item, formula, hand, simv, ok))
    return ok


class Scripted(Method):
    name = "scripted (test)"

    def decide(self, state):
        return {t.id: ROUTE[t.id] for t in state.new_tasks}


def build():
    cfg = sim.load_config(None, {"nodes": 3, "auvs": 1, "cycles_per_bit": 1e4})
    tasks = [(0, 0, 2e5), (0, 1, 2e5), (0, 2, 2e5), (1, 2, 2e5), (2, 0, 2e5), (3, 1, 8e5)]
    sc = sim.explicit(cfg, [(0, 0, 180), (1980, 0, 180), (990, 500, 180)], [(990, 0, 190)], (990, 0, 0), tasks)
    return cfg, sc


def test_hand_vs_simulator():
    cfg, sc = build()
    res = sim.run(cfg, sc, Scripted())
    by_id = {r["id"]: r for r in res.tasks}
    assert [(t.id, t.node, t.arrival_s) for t in sc.tasks] == [(0, 0, 0.0), (1, 1, 0.0), (2, 2, 0.0), (3, 2, 15.0),
                                                               (4, 0, 30.0), (5, 1, 45.0)]
    ok = True
    for k, h in HAND.items():
        r = by_id[k]
        ok &= row(f"task {k} success", "-", h["success"], r["success"], 0)
        for key in ("finish_s", "fail_s", "delay_s", "tx_s", "prop_s", "queue_s", "compute_s"):
            if key in h:
                ok &= row(f"task {k} {key}", h[key][0], h[key][1], r[key], 1e-5)
    for comp, (formula, v) in HAND_E.items():
        ok &= row(f"energy {comp} [J]", formula, v, res.energy_j.get(comp, 0.0), 1e-6)
    s = res.summary()
    ok &= row("energy TOTAL [J]", "sum of the rows above", HAND_TOTAL, s["total_energy_j"], 1e-6)
    ok &= row("success rate", "5 of 6 tasks", 5 / 6, s["success_rate"], 1e-12)
    assert set(res.energy_j) == set(HAND_E), set(res.energy_j) ^ set(HAND_E)
    assert ok, "hand and simulator differ (see table)"


def test_total_equals_sum_of_components():
    """Total energy = math.fsum of the components, in the hand scenario and in a generated one."""
    cfg, sc = build()
    res = sim.run(cfg, sc, Scripted())
    assert abs(res.summary()["total_energy_j"] - math.fsum(res.energy_j.values())) <= 1e-9
    cfg_g, mix = _generated_cfg(), _Mix()
    for seed in (1000, 1001):
        r = sim.run(cfg_g, sim.generate(cfg_g, seed), mix)
        tot, parts = r.summary()["total_energy_j"], math.fsum(r.energy_j.values())
        row(f"generated seed {seed}: total vs sum of components [J]", "fsum(components)", parts, tot, 1e-9)
        assert abs(tot - parts) <= 1e-9


class _Mix(Method):
    """Seeded random routes (test helper): exercises every route and the split."""
    name = "mix (test)"

    def reset(self, scenario, cfg):
        import numpy as np
        self.rng = np.random.default_rng(11)

    def decide(self, state):
        out = {}
        for t in state.new_tasks:
            tgt = ("local", "auv", "buoy", "cloud")[int(self.rng.integers(4))]
            out[t.id] = Assignment(tgt, split=float(self.rng.choice([0.5, 1.0])))
        return out


def _generated_cfg():
    """3 nodes, 1 AUV, 1 buoy generated from config + seed; fixed task size so no data file is needed."""
    return sim.load_config(None, {"nodes": 3, "auvs": 1, "lambda_per_node_per_slot": 0.5,
                                  "task_sizes": {"source": "fixed", "bits": 2e5}})


def test_same_seed_identical():
    """Same seed -> identical scenario, task records and energy (exact equality); another seed -> different."""
    cfg = _generated_cfg()
    a, b = sim.generate(cfg, 1000), sim.generate(cfg, 1000)
    assert (a.nodes_xyz == b.nodes_xyz).all() and a.tasks == b.tasks
    ra, rb = sim.run(cfg, a, _Mix()), sim.run(cfg, b, _Mix())
    assert ra.tasks == rb.tasks and ra.energy_j == rb.energy_j
    c = sim.generate(cfg, 1001)
    assert not ((c.nodes_xyz == a.nodes_xyz).all() and c.tasks == a.tasks)
    row("same seed: task records identical", "exact ==", True, ra.tasks == rb.tasks, 0)
    row("same seed: energy identical", "exact ==", True, ra.energy_j == rb.energy_j, 0)
    row("seed 1000 vs 1001: scenarios differ", "-", True, not (c.tasks == a.tasks), 0)
    row("generated: tasks in seed 1000", "-", len(a.tasks), len(ra.tasks), 0)


def _fmt(v):
    if isinstance(v, bool):
        return str(v)
    return f"{v:.6f}"


if __name__ == "__main__":
    tests = [test_hand_vs_simulator, test_total_equals_sum_of_components, test_same_seed_identical]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{'item':<52}{'hand formula':<36}{'hand':>14}{'simulator':>14}  match")
    for item, formula, h, s, ok in ROWS:
        print(f"{item:<52}{formula:<36}{_fmt(h):>14}{_fmt(s):>14}  {'yes' if ok else 'NO'}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
