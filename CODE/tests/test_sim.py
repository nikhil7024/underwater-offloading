"""Tests for CODE/sim (STUDY_PLAN Day 3, written 2026-12-03).

Run:  python3 CODE/tests/test_sim.py      (or python3 -m pytest CODE/tests/test_sim.py)
Output saved in CODE/tests/test_sim_output.txt.

Kinds: HAND (expected value written out with literal numbers and units), PROPERTY (must hold by construction),
CROSS-CHECK (independent implementation: CODE/tests/scenario_checks.py, written before the simulator), INFO.
Seeds: hand tests have no randomness; property tests use evaluation-style seeds 1000-1002; the cross-check uses the
validation seeds 0-9 (the seeds scenario_checks was run on). Missing MSMU data -> SKIP.

Hand geometry (used throughout): node 0 at (0, 0, 180 m), AUV 0 at (990, 0, 190 m), buoy at (990, 0, 0 m).
  d(node0, AUV0) = sqrt(990^2 + 10^2) = 990.0505 m  -> EVO tier 2.8 W, SNR >> 10 dB, rate = cap 13 900 bit/s
  d(AUV0, buoy)  = 190 m                            -> 2.8 W, 13 900 bit/s
Task: Z = 2e5 bit, c_b = 1e4 cycle/bit -> C = 2e9 cycle.
"""
import json
import math
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import sim  # noqa: E402
from sim import Assignment, Method  # noqa: E402

MSMU_DIR = os.path.join(HERE, "..", "..", "DATA", "raw", "MSMU-UAV-CO", "data")
RESULTS = []

# ---- hand constants (literal arithmetic, units in comments) ----
TX = 2e5 / 13900.0              # 14.388489 s   airtime of 2e5 bit at 13 900 bit/s
PROP_NA = 990.0505 / 1500.0     # 0.6600337 s   990.0505 m / 1500 m/s
PROP_AB = 190.0 / 1500.0        # 0.1266667 s
T_AUV = 2e9 / 1.5e9             # 1.3333333 s
T_BUOY = 2e9 / 5.2e9            # 0.3846154 s
T_CLOUD = 2e9 / 50e9            # 0.04 s
T_SAT = 2e5 / 1e5               # 2 s at 0.1 Mbit/s
SAT_DELAY = 2 * 1369.9e3 / 3e8  # 0.0091327 s   two legs of 1369.9 km (PARAMETERS B.5)


class Skip(Exception):
    pass


def check(name, computed, expected, tol, kind="HAND"):
    RESULTS.append((name, float(computed), expected, tol, kind))
    assert abs(computed - expected) <= tol, f"{name}: {computed:.9g} vs {expected} ± {tol}"


def info(name, value):
    RESULTS.append((name, float(value), None, None, "INFO"))


class Fixed(Method):
    """Same assignment for every task (test helper, not a study method)."""
    def __init__(self, a, name="fixed"):
        self.a, self.name = a, name

    def decide(self, state):
        return {t.id: self.a for t in state.new_tasks}


def hand_cfg(**over):
    o = {"nodes": 1, "auvs": 1, "cycles_per_bit": 1e4}
    o.update(over)
    return sim.load_config(None, o)


def hand_run(assignment, tasks=((0, 0, 2e5),), nodes=((0, 0, 180),), auvs=((990, 0, 190),), buoy=(990, 0, 0),
             method=None, **over):
    cfg = hand_cfg(nodes=len(nodes), auvs=len(auvs), **over)
    sc = sim.explicit(cfg, nodes, auvs, buoy, list(tasks))
    return sim.run(cfg, sc, method or Fixed(assignment))


# ================================================================== HAND: one task per route
def test_hand_local():
    """C/f = 2e9 / 60e6 = 33.3333 s; E = 0.1584 W * 33.3333 s = 5.28 J (MCU, PARAMETERS B.3)."""
    r = hand_run(Assignment("local"))
    t = r.tasks[0]
    check("local delay [s]", t["delay_s"], 2e9 / 60e6, 1e-9)
    check("local compute [s]", t["compute_s"], 2e9 / 60e6, 1e-9)
    check("local node_compute energy [J]", r.energy_j["node_compute"], 0.1584 * 2e9 / 60e6, 1e-9)
    assert t["success"]


def test_hand_auv():
    """delay = 14.3885 + 0.6600 + 1.3333 = 16.3819 s; node_tx 2.8 W * 14.3885 s = 40.2878 J;
    auv_rx 0.8 W * 14.3885 s = 11.5108 J; server 1e-28 * (1.5e9)^2 * 2e9 = 0.45 J."""
    r = hand_run(Assignment("auv", auv=0))
    t = r.tasks[0]
    check("auv delay [s]", t["delay_s"], TX + PROP_NA + T_AUV, 1e-6)
    check("auv tx [s]", t["tx_s"], TX, 1e-9)
    check("auv prop [s]", t["prop_s"], PROP_NA, 1e-6)
    check("auv queue [s]", t["queue_s"], 0.0, 1e-12)
    check("node_tx [J]", r.energy_j["node_tx"], 2.8 * TX, 1e-9)
    check("auv_rx [J]", r.energy_j["auv_rx"], 0.8 * TX, 1e-9)
    check("server_compute_auv [J]", r.energy_j["server_compute_auv"], 1e-28 * 1.5e9 ** 2 * 2e9, 1e-12)


def test_hand_buoy():
    """+ relay 14.3885 s on the same AUV modem + 190/1500 s + 2e9/5.2e9 s; buoy compute 1e-28*(5.2e9)^2*2e9 = 5.408 J."""
    r = hand_run(Assignment("buoy", auv=0))
    t = r.tasks[0]
    check("buoy delay [s]", t["delay_s"], TX + PROP_NA + TX + PROP_AB + T_BUOY, 1e-6)
    check("auv_tx [J]", r.energy_j["auv_tx"], 2.8 * TX, 1e-9)
    check("buoy_rx [J]", r.energy_j["buoy_rx"], 0.8 * TX, 1e-9)
    check("server_compute_buoy [J]", r.energy_j["server_compute_buoy"], 1e-28 * 5.2e9 ** 2 * 2e9, 1e-9)


def test_hand_cloud():
    """+ satellite 2e5/1e5 = 2 s + 2 x 1369.9 km / 3e8 m/s + 2e9/50e9 s; cloud compute 1e-28*(5e10)^2*2e9 = 500 J."""
    r = hand_run(Assignment("cloud", auv=0))
    t = r.tasks[0]
    check("cloud delay [s]", t["delay_s"], TX + PROP_NA + TX + PROP_AB + T_SAT + SAT_DELAY + T_CLOUD, 1e-5)
    check("server_compute_cloud [J]", r.energy_j["server_compute_cloud"], 1e-28 * 5e10 ** 2 * 2e9, 1e-6)


# ================================================================== HAND: queueing, drop rule, split, power, infeasible
def test_hand_queueing_shared_modem():
    """Two nodes at the same distance (990 m) upload to AUV 0 in slot 0. Node 0 goes first (task order: time,
    node, size); node 1 waits one airtime: queue = 14.3885 s, delay = 16.3819 + 14.3885 = 30.7704 s.
    Its CPU stage starts at 2*14.3885 + 0.66 = 29.437 s, after node 0's ends at 16.38 s -> no CPU wait."""
    r = hand_run(Assignment("auv", auv=0), tasks=((0, 0, 2e5), (0, 1, 2e5)),
                 nodes=((0, 0, 180), (1980, 0, 180)))
    t0, t1 = r.tasks
    check("first task queue [s]", t0["queue_s"], 0.0, 1e-12)
    check("second task queue [s]", t1["queue_s"], TX, 1e-9)
    check("second task delay [s]", t1["delay_s"], 2 * TX + PROP_NA + T_AUV, 1e-6)


def test_hand_drop_at_deadline():
    """c_b = 1e5: C = 2e10 cycle -> 333.3 s local > 120 s. Task 0 (slot 0) is cut at 120 s: energy 0.1584 W x 120 s =
    19.008 J. Task 1 (slot 1, same node) waits 120 - 15 = 105 s, runs 120 -> 135 s and is cut: 0.1584 x 15 = 2.376 J."""
    r = hand_run(Assignment("local"), tasks=((0, 0, 2e5), (1, 0, 2e5)), cycles_per_bit=1e5)
    t0, t1 = r.tasks
    assert not t0["success"] and not t1["success"]
    assert t0["fail_reason"].startswith("deadline reached in service")
    check("task 0 fail time [s]", t0["fail_s"], 120.0, 1e-9)
    check("task 1 queue [s]", t1["queue_s"], 105.0, 1e-9)
    check("task 1 fail time [s]", t1["fail_s"], 135.0, 1e-9)
    check("node_compute energy, cut at deadlines [J]", r.energy_j["node_compute"], 0.1584 * (120 + 15), 1e-9)


def test_hand_serve_to_completion_option():
    """drop_at_deadline = False: task 0 runs 333.33 s and fails the deadline; full energy 0.1584 x 333.33 = 52.8 J."""
    r = hand_run(Assignment("local"), cycles_per_bit=1e5, drop_at_deadline=False)
    t = r.tasks[0]
    assert not t["success"]
    check("finish [s]", t["finish_s"], 2e10 / 60e6, 1e-6)
    check("node_compute energy, no drop [J]", r.energy_j["node_compute"], 0.1584 * 2e10 / 60e6, 1e-6)


def test_hand_split():
    """split 0.5: local half 1e9/60e6 = 16.6667 s; offloaded half 1e5/13900 + 0.66 + 1e9/1.5e9 = 8.5209 s.
    delay = max = 16.6667 s; node_compute 0.1584 x 16.6667 = 2.64 J; node_tx 2.8 x 7.1942 = 20.1439 J."""
    r = hand_run(Assignment("auv", auv=0, split=0.5))
    t = r.tasks[0]
    check("split delay [s]", t["delay_s"], 1e9 / 60e6, 1e-6)
    check("split node_compute [J]", r.energy_j["node_compute"], 0.1584 * 1e9 / 60e6, 1e-9)
    check("split node_tx [J]", r.energy_j["node_tx"], 2.8 * 1e5 / 13900, 1e-9)


def test_hand_power_level_and_validation():
    """p_tx 35 W at 990 m: same rate (cap), node_tx = 35 W x 14.3885 s = 503.597 J. 7 W is not an EVO level."""
    r = hand_run(Assignment("auv", auv=0, p_tx_w=35.0))
    check("node_tx at 35 W [J]", r.energy_j["node_tx"], 35.0 * TX, 1e-6)
    try:
        hand_run(Assignment("auv", auv=0, p_tx_w=7.0))
    except ValueError:
        pass
    else:
        raise AssertionError("p_tx 7 W must be rejected")


def test_hand_infeasible_link():
    """AUV at 4000 m > d_max 3500 m: the task fails at once, no per-task energy."""
    r = hand_run(Assignment("auv", auv=0), auvs=((4000, 0, 190),))
    t = r.tasks[0]
    assert not t["success"] and t["fail_reason"].startswith("infeasible")
    assert "node_tx" not in r.energy_j


def test_hand_constant_terms():
    """node listen 0.005 W x 300 s = 1.5 J per node; AUV hover (hotel) 15 W x 300 s = 4500 J per AUV."""
    r = hand_run(Assignment("local"), tasks=((0, 0, 2e5), (0, 1, 2e5)), nodes=((0, 0, 180), (10, 0, 180)),
                 auvs=((990, 0, 190), (990, 990, 190)))
    check("node_listen [J]", r.energy_j["node_listen"], 2 * 1.5, 1e-9)
    check("auv_hover [J]", r.energy_j["auv_hover"], 2 * 4500.0, 1e-9)


def test_hand_energy_switch():
    """Switch transmit off: node_tx and auv_tx become 0; nothing else changes."""
    on = hand_run(Assignment("buoy", auv=0))
    off = hand_run(Assignment("buoy", auv=0), energy={"switches": {"transmit": False}})
    assert off.energy_j["node_tx"] == 0.0 and off.energy_j["auv_tx"] == 0.0
    for k in ("auv_rx", "buoy_rx", "server_compute_buoy", "node_listen", "auv_hover"):
        assert off.energy_j[k] == on.energy_j[k], k
    assert off.tasks[0]["delay_s"] == on.tasks[0]["delay_s"]


# ================================================================== interface
def test_state_backlog_and_plan():
    """Two tasks from node 0 to AUV 0 in slot 0. At slot 1 (t = 15 s) the modem holds task 2 until 2 x 14.3885 =
    28.777 s -> backlog ('chan', 0) = (1 job, 13.777 s). plan() service times equal the hand values."""
    seen = {}

    class Probe(Method):
        name = "probe"

        def decide(self, state):
            if state.slot == 0:
                p = state.plan(state.new_tasks[0], Assignment("auv", auv=0))
                seen["plan"] = [(s.resource, s.service_s, s.prop_after_s) for s in p[0]]
            if state.slot == 1:
                seen["backlog"] = state.backlog.get(("chan", 0))
            return {t.id: Assignment("auv", auv=0) for t in state.new_tasks}

    hand_run(None, tasks=((0, 0, 2e5), (0, 0, 2e5)), method=Probe())
    n, work = seen["backlog"]
    assert n == 1
    check("backlog work at t = 15 s [s]", work, 2 * TX - 15.0, 1e-9)
    (r1, s1, p1), (r2, s2, p2) = seen["plan"]
    assert r1 == ("chan", 0) and r2 == ("cpu_auv", 0)
    check("plan tx [s]", s1, TX, 1e-9)
    check("plan prop [s]", p1, PROP_NA, 1e-6)
    check("plan cpu [s]", s2, T_AUV, 1e-9)


def test_missing_assignment_raises():
    class Lazy(Method):
        name = "lazy"

        def decide(self, state):
            return {}
    try:
        hand_run(None, method=Lazy())
    except ValueError:
        return
    raise AssertionError("missing assignment must raise")


# ================================================================== PROPERTY on generated scenarios
class RandomMix(Method):
    """Random target per task (seeded) – exercises every route; test helper only."""
    name = "random-mix"

    def reset(self, scenario, cfg):
        self.rng = np.random.default_rng(7)

    def decide(self, state):
        out = {}
        for t in state.new_tasks:
            tgt = ("local", "auv", "buoy", "cloud")[self.rng.integers(4)]
            out[t.id] = Assignment(tgt, split=float(self.rng.choice([0.5, 1.0])))
        return out


def _cfg_generated():
    if not os.path.exists(os.path.join(MSMU_DIR, "subtask_table.csv")):
        raise Skip("MSMU subtask_table.csv not found")
    return sim.load_config(os.path.join(HERE, "..", "experiments", "default_M.json"))


def test_property_delay_identity_and_deadline():
    """For every successful task: delay = tx + prop + queue + compute of its critical branch, and finish <= deadline.
    No energy component is negative."""
    cfg = _cfg_generated()
    for seed in (1000, 1001, 1002):
        r = sim.run(cfg, sim.generate(cfg, seed), RandomMix())
        for t in r.tasks:
            if t["success"]:
                s = t["tx_s"] + t["prop_s"] + t["queue_s"] + t["compute_s"]
                assert abs(t["delay_s"] - s) < 1e-6, (seed, t["id"], t["delay_s"], s)
                assert t["finish_s"] <= t["deadline_s"] + 1e-9
            else:
                assert t["fail_s"] is not None and t["fail_s"] <= t["deadline_s"] + 1e-9
        assert all(v >= 0 for v in r.energy_j.values())
        if seed == 1000:
            s = r.summary()
            info("random-mix seed 1000: tasks", s["n_tasks"])
            info("random-mix seed 1000: success rate", s["success_rate"])


def test_property_deterministic():
    cfg = _cfg_generated()
    a = sim.run(cfg, sim.generate(cfg, 1000), RandomMix()).summary()
    b = sim.run(cfg, sim.generate(cfg, 1000), RandomMix()).summary()
    c = sim.run(cfg, sim.generate(cfg, 1001), RandomMix()).summary()
    a.pop("decide_s_mean"), a.pop("decide_s_max"), b.pop("decide_s_mean"), b.pop("decide_s_max")
    assert a == b
    assert c["n_tasks"] != a["n_tasks"] or c["success_rate"] != a["success_rate"]


def test_config_file_roundtrip_and_save():
    """Config from a JSON file; unknown keys rejected; save() writes config/summary/tasks next to each other."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "c.json")
        with open(p, "w") as f:
            json.dump({"nodes": 1, "auvs": 1, "lambda_per_node_per_slot": 0.5}, f)
        cfg = sim.load_config(p)
        assert cfg["lambda_per_node_per_slot"] == 0.5 and cfg["f_auv_hz"] == 1.5e9
        try:
            sim.load_config(None, {"lamda": 1})
        except KeyError:
            pass
        else:
            raise AssertionError("unknown key must raise")
        r = hand_run(Assignment("local"))
        r.save(os.path.join(d, "out"))
        assert sorted(os.listdir(os.path.join(d, "out"))) == ["config.json", "summary.json", "tasks.csv"]


# ================================================================== CROSS-CHECK with scenario_checks.py
class LocalOnly(Method):
    name = "local-only (test)"

    def decide(self, state):
        return {t.id: Assignment("local") for t in state.new_tasks}


class NearestAUV(Method):
    name = "nearest-AUV (test)"

    def decide(self, state):
        return {t.id: Assignment("auv") for t in state.new_tasks}


def test_crosscheck_scenario_checks():
    """Independent implementation: scenario_checks.run (written before the simulator, no drop rule, same RNG order).
    With drop_at_deadline = False, λ 1.0, scale M, validation seeds 0-9, the per-seed task count and the
    local-only and nearest-AUV success shares must match exactly."""
    cfg0 = _cfg_generated()
    cfg = sim.load_config(os.path.join(HERE, "..", "experiments", "default_M.json"), {"drop_at_deadline": False,
                                                                                          "cycles_per_bit_range": None})
    # scenario_checks has one c_b (1e4) for every task -> compare against the single-c_b scenario (review 3 Dec #4)
    sys.argv = [sys.argv[0]]
    import scenario_checks as scn
    scn.AUVS = {"M": scn.place_auvs(5, scn.SCALES["M"]["side"])}
    pool, _ = scn.load_msmu(MSMU_DIR)
    loc_s, off_s, loc_r, off_r = [], [], [], []
    for seed in range(10):
        ref = scn.run("M", seed, pool, lam=1.0)
        sc = sim.generate(cfg, seed)
        a = sim.run(cfg, sc, LocalOnly())
        b = sim.run(cfg, sc, NearestAUV())
        assert len(a.tasks) == ref["n"], (seed, len(a.tasks), ref["n"])
        loc_s.append(a.summary()["success_rate"]); off_s.append(b.summary()["success_rate"])
        loc_r.append(ref["local"]); off_r.append(ref["offload"])
    check("local-only success, mean seeds 0-9 (vs scenario_checks)", np.mean(loc_s), float(np.mean(loc_r)), 1e-12,
          "CROSS-CHECK")
    check("nearest-AUV success, mean seeds 0-9 (vs scenario_checks)", np.mean(off_s), float(np.mean(off_r)), 1e-12,
          "CROSS-CHECK")
    # with the drop rule (the study's rule) – info only
    dl = [sim.run(cfg0, sim.generate(cfg0, s), LocalOnly()).summary()["success_rate"] for s in range(10)]
    do = [sim.run(cfg0, sim.generate(cfg0, s), NearestAUV()).summary()["success_rate"] for s in range(10)]
    info("local-only success with drop rule, seeds 0-9", np.mean(dl))
    info("nearest-AUV success with drop rule, seeds 0-9", np.mean(do))


def test_per_task_cycles_per_bit():
    """Review 3 Dec #4: c_b ~ U[lo, hi] per task from its own RNG stream. Same seed -> same draws; positions,
    arrivals and sizes identical to the single-c_b scenario; every c_b inside [lo, hi]."""
    base = {"nodes": 6, "auvs": 2, "task_sizes": {"source": "fixed", "bits": 2e5}}
    c0 = sim.load_config(None, base)
    c1 = sim.load_config(None, dict(base, cycles_per_bit_range=[7324.0, 14648.0]))
    a, b, a2 = sim.generate(c1, 3), sim.generate(c0, 3), sim.generate(c1, 3)
    assert len(a.tasks) == len(b.tasks) > 0
    assert all((x.node, x.arrival_s, x.bits) == (y.node, y.arrival_s, y.bits) for x, y in zip(a.tasks, b.tasks))
    assert [t.cycles for t in a.tasks] == [t.cycles for t in a2.tasks], "same seed must give the same c_b"
    cb = [t.cycles / t.bits for t in a.tasks]
    assert all(7324.0 <= v <= 14648.0 for v in cb) and len(set(cb)) == len(cb), cb[:5]
    assert all(math.isclose(t.cycles / t.bits, 1e4) for t in b.tasks)


# ================================================================== runner
if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = skipped = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Skip as e:
            skipped += 1
            print(f"SKIP  {t.__name__}: {e}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{'check':<62}{'computed':>14}{'expected':>14}{'tol':>8}  kind")
    for name, c, e, tol, kind in RESULTS:
        es = "-" if e is None else f"{e:.9g}"
        ts = "-" if tol is None else f"{tol:.1g}"
        print(f"{name:<62}{c:>14.9g}{es:>14}{ts:>8}  {kind}")
    print(f"\n{len(tests) - failed - skipped} passed, {skipped} skipped, {failed} failed (of {len(tests)})")
    sys.exit(1 if failed else 0)
