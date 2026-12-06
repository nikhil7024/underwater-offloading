"""Hand-checked decisions of M1–M4 on 3-node, 1-AUV, 1-buoy scenarios (STUDY_PLAN Day 4, 2026-12-03).

Run:  python3 CODE/tests/test_methods.py      Output: CODE/tests/test_methods_output.txt
Prints hand decision/finish next to the simulator's. Hand values: literal arithmetic below (no model code).

Scenario A (as test_hand_3node.py): node0 (0,0,180), node1 (1980,0,180), node2 (990,500,180); AUV (990,0,190);
buoy (990,0,0). Three tasks in slot 0, one per node, Z = 2e5 bit, c_b = 1e4 -> C = 2e9 cycle.
  distances  node->AUV: 990.0505, 990.0505, 500.1000 m      node->buoy: 1006.2306, 1006.2306, 531.4132 m
  TX = 2e5/13900 = 14.388489 s   (every link <= 3500 m runs at the cap; power tier 2.8 W <= 1 km, 8 W <= 2 km)
  prop = d/1500: PNA = 0.660034, PN2 = 0.333400, PB0 = PB1 = 0.670820, PB2 = 0.354276 s
  T_LOC = 33.333333, T_AUV = 1.333333, T_BUOY = 0.384615, T_CLOUD = 0.04, T_SAT = 2, SAT_D = 0.009133 s
Scenario B (for M4): same nodes and AUV, buoy moved to (1980, 0, 0) -> node1 is 180 m from the buoy.
  node->buoy: 1988.1645, 180.0000, 1123.5880 m;  gamma1 = 990.0505, 990.0505, 500.1000 m
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import sim  # noqa: E402
from methods import A14TierRule, GreedyMinDelay, LocalOnly, NearestAUV, a14_target  # noqa: E402

TX = 2e5 / 13900.0
PNA, PN2 = 990.0505 / 1500, 500.1000 / 1500
PB0, PB2 = 1006.2306 / 1500, 531.4132 / 1500
T_LOC, T_AUV, T_BUOY, T_CLOUD, T_SAT, SAT_D = 2e9 / 60e6, 2e9 / 1.5e9, 2e9 / 5.2e9, 2e9 / 50e9, 2.0, 2 * 1369.9e3 / 3e8
NODES = [(0, 0, 180), (1980, 0, 180), (990, 500, 180)]
TASKS = [(0, 0, 2e5), (0, 1, 2e5), (0, 2, 2e5)]
ROWS = []


def scen(buoy):
    cfg = sim.load_config(None, {"nodes": 3, "auvs": 1, "cycles_per_bit": 1e4})
    return cfg, sim.explicit(cfg, NODES, [(990, 0, 190)], buoy, TASKS)


def route(r):
    if r["target"] in ("buoy", "cloud"):
        return f"{r['target']}/{r['via']}"
    return r["target"]


def compare(method_label, res, hand):
    """hand: {task id: (route, finish formula, finish value)}"""
    ok = True
    for r in res.tasks:
        h_route, h_formula, h_fin = hand[r["id"]]
        same = route(r) == h_route and r["success"] and abs(r["finish_s"] - h_fin) <= 1e-5
        ROWS.append((method_label, r["id"], h_route, route(r), h_formula, h_fin, r["finish_s"], same))
        ok &= same
    assert ok, f"{method_label}: hand and simulator differ"


def test_m1_local_only():
    """Every task local; each node has one task -> finish = T_LOC = 33.333 s; node energy 3 x 0.1584 x T_LOC = 15.84 J."""
    cfg, sc = scen((990, 0, 0))
    res = sim.run(cfg, sc, LocalOnly())
    compare("M1", res, {i: ("local", "T_LOC", T_LOC) for i in range(3)})
    assert abs(res.energy_j["node_compute"] - 3 * 0.1584 * T_LOC) < 1e-9


def test_m2_nearest_auv():
    """All to the only AUV, modem FCFS in task order: finish 0: TX+PNA+T_AUV; 1: 2TX+PNA+T_AUV; 2: 3TX+PN2+T_AUV
    (AUV CPU is free each time: tasks reach it at 15.05, 29.44, 43.50 s and each takes 1.33 s)."""
    cfg, sc = scen((990, 0, 0))
    res = sim.run(cfg, sc, NearestAUV())
    compare("M2", res, {0: ("auv", "TX+PNA+T_AUV", TX + PNA + T_AUV),
                        1: ("auv", "2TX+PNA+T_AUV", 2 * TX + PNA + T_AUV),
                        2: ("auv", "3TX+PN2+T_AUV", 3 * TX + PN2 + T_AUV)})


def test_m3_greedy():
    """Hand greedy, tasks in order 0, 1, 2 (estimates = realised here, nothing else in flight):
    task 0: local 33.333 | AUV TX+PNA+T_AUV = 16.382 | buoy direct TX+PB0+T_BUOY = 15.444 | cloud direct
            TX+PB0+T_SAT+SAT_D+T_CLOUD = 17.108 | via-AUV routes > 29 s          -> buoy/direct (15.444)
    task 1: AUV modem free -> 16.382 | buoy direct waits TX: 2TX+PB0+T_BUOY = 29.832 -> auv (16.382)
    task 2: AUV waits TX: 2TX+PN2+T_AUV = 30.444 | buoy direct waits TX: 2TX+PB2+T_BUOY = 29.516 |
            cloud direct 2TX+PB2+T_SAT+SAT_D+T_CLOUD = 31.180 | local 33.333          -> buoy/direct (29.516)"""
    cfg, sc = scen((990, 0, 0))
    m = GreedyMinDelay()
    res = sim.run(cfg, sc, m)
    hand = {0: ("buoy/direct", "TX+PB0+T_BUOY", TX + PB0 + T_BUOY),
            1: ("auv", "TX+PNA+T_AUV", TX + PNA + T_AUV),
            2: ("buoy/direct", "2TX+PB2+T_BUOY", 2 * TX + PB2 + T_BUOY)}
    compare("M3", res, hand)
    for i, (_, _, v) in hand.items():
        assert abs(m.last_estimates[i] - v) < 1e-5, (i, m.last_estimates[i], v)
    # energy: task 0's direct link is 1006 m -> 8 W tier; tasks 1, 2 at 2.8 W
    assert abs(res.energy_j["node_tx"] - (8.0 + 2.8 + 2.8) * TX) < 1e-6


def test_m4_a14_rule_buoy_and_cloud():
    """Scenario B. Rule: node0 gamma1 990.05 <= gamma2 1988.16 -> AUV; node1 990.05 > 180 -> buoy if a = 1e4 < eta,
    else cloud; node2 500.10 <= 1123.59 -> AUV.
    eta = 2e4 (> a): finish 0: TX+PNA+T_AUV = 16.382; 1: TX + 180/1500 + T_BUOY = 14.893; 2: 2TX+PN2+T_AUV = 30.444
    eta = 1e4 (= a, rule says a >= eta -> LEO): task 1 finish TX + 0.12 + T_SAT + SAT_D + T_CLOUD = 16.558"""
    cfg, sc = scen((1980, 0, 0))
    res = sim.run(cfg, sc, A14TierRule(eta=2e4))
    compare("M4 (eta 2e4)", res, {0: ("auv", "TX+PNA+T_AUV", TX + PNA + T_AUV),
                                  1: ("buoy/direct", "TX+180/1500+T_BUOY", TX + 0.12 + T_BUOY),
                                  2: ("auv", "2TX+PN2+T_AUV", 2 * TX + PN2 + T_AUV)})
    res = sim.run(cfg, sc, A14TierRule(eta=1e4))
    compare("M4 (eta 1e4)", res, {0: ("auv", "TX+PNA+T_AUV", TX + PNA + T_AUV),
                                  1: ("cloud/direct", "TX+0.12+T_SAT+SAT_D+T_CLOUD",
                                      TX + 0.12 + T_SAT + SAT_D + T_CLOUD),
                                  2: ("auv", "2TX+PN2+T_AUV", 2 * TX + PN2 + T_AUV)})


def test_m4_rule_table():
    """A14 §3 rule on its own, including the boundaries (gamma1 = gamma2 -> AUV; a = eta -> LEO)."""
    cases = [((100, 200, 5, 10), "auv"), ((200, 200, 50, 10), "auv"), ((300, 200, 5, 10), "buoy"),
             ((300, 200, 10, 10), "cloud"), ((300, 200, 50, 10), "cloud"),
             ((300, 200, 9999.999999999998, 1e4), "cloud")]   # float round-off of 1e4*Z/Z
    for args, want in cases:
        got = a14_target(*args)
        ROWS.append(("M4 rule", str(args), want, got, "gamma1, gamma2, a, eta", float("nan"), float("nan"),
                     got == want))
        assert got == want, (args, got, want)
    try:
        A14TierRule(eta=None)
    except ValueError:
        pass
    else:
        raise AssertionError("eta must be required")


if __name__ == "__main__":
    tests = [test_m1_local_only, test_m2_nearest_auv, test_m3_greedy, test_m4_a14_rule_buoy_and_cloud,
             test_m4_rule_table]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{'method':<14}{'task':<26}{'hand route':<14}{'sim route':<14}{'hand finish formula':<30}"
          f"{'hand [s]':>11}{'sim [s]':>11}  match")
    for m, i, hr, sr, f, hv, sv, ok in ROWS:
        print(f"{m:<14}{str(i):<26}{hr:<14}{sr:<14}{f:<30}{hv:>11.6f}{sv:>11.6f}  {'yes' if ok else 'NO'}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
