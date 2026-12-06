"""Tests for M7 (DDPG after A8) – CODE/methods/ddpg_a8.py, train_ddpg_a8.py (3 Dec 2026).

Run (needs the trained files in RESULTS/M7_training/; PyTorch only for the torch-vs-NumPy check, else SKIP):
    python3 CODE/tests/test_m7.py        Output: CODE/tests/test_m7_output.txt

HAND (one 2e5-bit task at node 0, hand geometry: AUV 990.05 m away, c_b 1e4):
  local branch (1−α)·2e9/60e6 = (1−α)·33.3333 s; offloaded branch α·(TX + 1.3333) + 0.6600 = α·15.7218 + 0.6600 s
  D(α) = max of the two -> equal at α* = (33.3333 − 0.6600)/(33.3333 + 15.7218) = 0.66604 (D = 11.1320 s)
  E(α) = (1−α)·5.28 + α·52.2486 J (linear)
  ω = 0   : reward −D(α)        -> best α = 0.666
  ω = 0.7 : reward −(0.3·D + 0.7·E); slope for α < α*: 0.3·(−33.333) + 0.7·(46.969) = +22.88 > 0 -> best α = 0
  Reward values: ω 0.7, α 0 / 0.5 / 1: −(0.3·33.333 + 0.7·5.28) = −13.696; −(0.3·16.667 + 0.7·28.764) = −25.135;
  −(0.3·16.382 + 0.7·52.249) = −41.489
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(HERE, ".."))
import sim  # noqa: E402
from methods.ddpg_a8 import A8DDPG, NumpyActor, assignments_from_action, slot_reward, state_vector  # noqa: E402

TRAIN = os.path.join(ROOT, "RESULTS", "M7_training")
ROWS = []


class Skip(Exception):
    pass


def row(item, hand, code, ok):
    ROWS.append((item, hand, code, ok))
    assert ok, f"{item}: {hand} vs {code}"


def hand_env():
    cfg = sim.load_config(None, {"nodes": 1, "auvs": 1, "cycles_per_bit": 1e4})
    return cfg, sim.explicit(cfg, [(0, 0, 180)], [(990, 0, 190)], (990, 0, 0), [(0, 0, 2e5)])


def probe(fn):
    """Run fn(state, scenario) at the slot with the task."""
    cfg, sc = hand_env()
    out = {}

    class P(sim.Method):
        name = "probe"

        def decide(self, st):
            if st.new_tasks:
                out["v"] = fn(st, sc)
            return {t.id: sim.Assignment("local") for t in st.new_tasks}
    sim.run(cfg, sc, P())
    return out["v"]


def test_reward_hand_values():
    vals = probe(lambda st, sc: {a: slot_reward(st, assignments_from_action(st, [a]), 0.7) for a in (0.0, 0.5, 1.0)})
    for a, h in ((0.0, -13.696), (0.5, -25.135), (1.0, -41.489)):
        row(f"reward ω=0.7, α={a}", h, round(vals[a], 3), abs(vals[a] - h) < 1e-3)
    d = probe(lambda st, sc: slot_reward(st, assignments_from_action(st, [0.66604]), 0.0))
    row("reward ω=0, α*=0.66604 (= −11.132 s)", -11.132, round(d, 3), abs(d + 11.132) < 2e-3)


def test_action_mapping():
    a = probe(lambda st, sc: assignments_from_action(st, [0.25]))
    x = list(a.values())[0]
    row("α=0.25 -> Assignment('auv', auv=0, split=0.25)", ("auv", 0, 0.25), (x.target, x.auv, x.split),
        (x.target, x.auv, x.split) == ("auv", 0, 0.25))
    l = list(probe(lambda st, sc: assignments_from_action(st, [0.0])).values())[0]
    row("α=0 -> local", "local", l.target, l.target == "local")


def _require(path):
    if not os.path.exists(path):
        raise Skip(f"{path} missing (train first)")


def test_learned_alpha_matches_hand_optimum():
    """Deterministic actor of the two hand runs (400 episodes each) vs the hand optimum."""
    for w, exp, tol in (("0.0", 0.66604, 0.05), ("0.7", 0.0, 0.05)):
        p = os.path.join(TRAIN, f"hand_w{w}", "actor.npz")
        _require(p)
        act = NumpyActor(p)
        alpha = probe(lambda st, sc: float(act(state_vector(st, sc))[0]))
        row(f"learned α, ω={w} (hand optimum {exp})", exp, round(alpha, 4), abs(alpha - exp) <= tol)


def test_numpy_actor_equals_torch():
    try:
        import torch
    except ImportError:
        raise Skip("PyTorch not installed here")
    from methods.train_ddpg_a8 import HP, Actor
    ck = os.path.join(TRAIN, "main", "checkpoint.pt")
    _require(ck)
    c = torch.load(ck, weights_only=False)
    m = c["meta"]
    a = Actor(m["s_dim"], m["a_dim"], HP["h1"], HP["h2"])
    a.load_state_dict(c["actor"])
    s = np.random.default_rng(0).uniform(0, 1, m["s_dim"]).astype(np.float32)
    t = a(torch.from_numpy(s)).detach().numpy()
    n = NumpyActor(os.path.join(TRAIN, "main", "actor.npz"))(s)
    row("NumPy actor = PyTorch actor (max |diff|)", 0.0, float(np.abs(t - n).max()), np.abs(t - n).max() < 1e-5)


def test_state_backlog_layout():
    """D6.4 review #1: with_backlog appends node-CPU, AUV-modem and AUV-CPU queue work [s] / 120 s, read from
    State.backlog; layout length 3N + 5A; AUV coordinates stay last."""
    cfg = sim.load_config(os.path.join(HERE, "..", "experiments", "default_M.json"))
    sc = sim.generate(cfg, 0)
    seen = []

    class Grab(sim.Method):
        def decide(self, state):
            if state.slot == 4:
                seen.append(state)
            return {t.id: sim.Assignment("auv", auv=int(state.nearest_auv[t.node])) for t in state.new_tasks}

    sim.run(cfg, sc, Grab())
    st = seen[0]
    N, A = sc.n_nodes, sc.n_auvs
    v = state_vector(st, sc, True, True)
    assert v.shape == (3 * N + 5 * A,), v.shape
    w = lambda k: st.backlog.get(k, (0, 0.0))[1] / 120.0
    assert np.allclose(v[2 * N:3 * N], [w(("cpu_node", n)) for n in range(N)], atol=1e-6)
    assert np.allclose(v[3 * N:3 * N + A], [w(("chan", j)) for j in range(A)], atol=1e-6)
    assert np.allclose(v[3 * N + A:3 * N + 2 * A], [w(("cpu_auv", j)) for j in range(A)], atol=1e-6)
    assert np.allclose(v[-3 * A:], state_vector(st, sc, True, False)[-3 * A:])
    assert v[3 * N:3 * N + A].max() > 0, "all tasks go to AUVs, so some modem must be busy at slot 4"
    print(f"backlog inputs at slot 4: max AUV modem queue {v[3*N:3*N+A].max()*120:.1f} s")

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
    print(f"\n{'item':<52}{'hand':>26}  {'code':<26} ok")
    for item, h, c, ok in ROWS:
        print(f"{item:<52}{str(h):>26}  {str(c):<26} {'yes' if ok else 'NO'}")
    print(f"\n{len(tests) - failed - skipped} passed, {skipped} skipped, {failed} failed (of {len(tests)})")
    sys.exit(1 if failed else 0)
