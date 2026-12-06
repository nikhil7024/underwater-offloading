"""M7: DDPG partial offloading after [A8] Cepeda-Pacheco & Domingo, "Reinforcement Learning and Multi-Access Edge
Computing for 6G-Based Underwater Wireless Networks", IEEE Access 13:60627–, 2025.
Fidelity note: CODE/methods/FIDELITY_M7.md. Training: CODE/methods/train_ddpg_a8.py (PyTorch).
This file has NO PyTorch dependency: state, action mapping, reward and a NumPy actor for evaluation.

A8 (§IV, p.60637–60638; Table 2 p.60638):
  state   s(t) = [AUV coordinates, task sizes L_kj]
  action  c(t) = [AUV velocities, offloading ratios α_kj, MEC CPU shares f_kj]
  reward  z(t) = −Σ_k [(1−ω)·D_kj(t) + ω·E_kj(t)],  ω = 0.7 (Table 2)
  DDPG    actor/critic 400–300 ReLU, Adam lr 1e-3 (actor) / 2e-3 (critic), τ = 0.001, γ = 0.9, batch 64,
          exploration noise σ = 0.05, 2000 episodes × 60 slots, converged after ≈250 episodes (Fig. 4–5)
Here (deviations in FIDELITY_M7.md):
  state   [bits arriving at each node this slot / 3e5 bit] (N) + [AUV x, y / area side, depth / 200 m] (3A)
  action  α_n ∈ [0, 1] per node: every task of node n offloads the fraction α_n to its nearest AUV
          (Assignment("auv", split=α_n)); AUV velocities and CPU shares are not decisions in our simulator
  reward  −Σ over the slot's tasks [(1−ω)·D̂ + ω·Ê], D̂, Ê from the simulator's own route preview with an FCFS
          backlog estimate (methods/common.py) – A8's D and E are also model values, not measured
"""
from __future__ import annotations

import numpy as np

from sim import Assignment, Method

from .common import estimate_finish, free_times

BITS_SCALE = 3e5      # largest task size (PARAMETERS B.4) – state normalisation
DEPTH_SCALE = 200.0   # water depth H (PARAMETERS B.1) – state normalisation
CYCLES_SCALE = 3e5 * 14648.0   # largest task x largest c_b of the per-task range (PARAMETERS B.4, VALD)
BACKLOG_SCALE = 120.0          # deadline 8 x 15 s (PARAMETERS B.4) – queue work is given in deadlines


def state_vector(state, scenario, with_cycles=False, with_backlog=False):
    """A8 s(t): task sizes per node + AUV coordinates (normalised).
    with_cycles: also the CPU cycles arriving per node (needed when c_b varies per task; A8 has one fixed C, so its
    task size fixes the workload – extension [INFERENCE], review 3 Dec #4).
    with_backlog: also the queued work [s] at each node's CPU and at each AUV's modem and CPU (D6.4 review #1: M3, M5
    and M6 all see the backlog; extension [INFERENCE], FIDELITY_M7 D12).
    Layout: [bits (N) | cycles (N) | node CPU backlog (N) | AUV modem backlog (A) | AUV CPU backlog (A) | AUV xyz (3A)]."""
    N = scenario.n_nodes
    bits = np.zeros(N)
    cyc = np.zeros(N)
    for t in state.new_tasks:
        bits[t.node] += t.bits
        cyc[t.node] += t.cycles
    if np.isfinite(scenario.side_m):
        side = scenario.side_m
    else:                                  # hand-built scenario: extent of all positions
        pts = np.vstack([scenario.nodes_xyz[:, :2], scenario.auvs_xyz[:, :2], scenario.buoy_xyz[None, :2]])
        side = max(1.0, float(np.ptp(pts)))
    auv = scenario.auvs_xyz.copy()
    auv[:, :2] /= side
    auv[:, 2] /= DEPTH_SCALE
    parts = [bits / BITS_SCALE] + ([cyc / CYCLES_SCALE] if with_cycles else [])
    if with_backlog:
        A = scenario.n_auvs
        bl = state.backlog
        work = lambda key: bl.get(key, (0, 0.0))[1]
        parts += [np.array([work(("cpu_node", n)) for n in range(N)]) / BACKLOG_SCALE,
                  np.array([work(("chan", j)) for j in range(A)]) / BACKLOG_SCALE,
                  np.array([work(("cpu_auv", j)) for j in range(A)]) / BACKLOG_SCALE]
    parts += [auv.ravel()]
    return np.concatenate(parts).astype(np.float32)


def assignments_from_action(state, alpha):
    """α_n -> one Assignment per task: offload fraction α_n of every task of node n to its nearest AUV."""
    out = {}
    for t in state.new_tasks:
        a = float(np.clip(alpha[t.node], 0.0, 1.0))
        j = int(state.nearest_auv[t.node])
        out[t.id] = Assignment("local") if a <= 0.0 else Assignment("auv", auv=j, split=a)
    return out


def slot_reward(state, assignments, omega, deadline_penalty=0.0):
    """A8 z(t) = −Σ[(1−ω)D + ωE] over this slot's tasks, D and E estimated FCFS (tasks in arrival order).
    deadline_penalty P (review_1 #3 probe, 4 Dec; 0 = A8's reward): each task whose estimated finish is after its
    deadline adds −(1−ω)·P, i.e. it is charged P extra seconds of delay [ASSUMPTION: P = 120 s, one deadline]."""
    free = free_times(state)
    r = 0.0
    for t in state.new_tasks:
        br = state.plan(t, assignments[t.id])
        if br is None:
            return -1e6                                    # infeasible link (not reachable with nearest AUV here)
        fin, upd = estimate_finish(state, br, free)
        free.update(upd)
        e = sum(sum(st.energy_j.values()) for b in br for st in b)
        r -= (1 - omega) * (fin - t.arrival_s) + omega * e
        if deadline_penalty and fin > t.deadline_s:
            r -= (1 - omega) * deadline_penalty
    return r


class NumpyActor:
    """Inference-only copy of the trained actor: ReLU(400) -> ReLU(300) -> sigmoid(N)."""

    def __init__(self, path):
        w = np.load(path)
        self.W = [w["W0"], w["W1"], w["W2"]]
        self.b = [w["b0"], w["b1"], w["b2"]]

    def __call__(self, s):
        h = np.maximum(self.W[0] @ s + self.b[0], 0.0)
        h = np.maximum(self.W[1] @ h + self.b[1], 0.0)
        return 1.0 / (1.0 + np.exp(-(self.W[2] @ h + self.b[2])))


class A8DDPG(Method):
    """Evaluation policy (deterministic actor, no exploration noise)."""
    name = "M7 DDPG (A8)"

    def __init__(self, weights_path, omega=0.7):
        self.actor = NumpyActor(weights_path)
        self.omega = omega

    def reset(self, scenario, cfg):
        self.sc = scenario
        self.alphas = []
        n_in = self.actor.W[0].shape[1]           # the trained actor's input size tells which state layout it uses
        N, A = scenario.n_nodes, scenario.n_auvs
        layouts = {N + 3 * A: (False, False), 2 * N + 3 * A: (True, False), 3 * N + 5 * A: (True, True)}
        if n_in not in layouts:
            raise ValueError(f"actor input {n_in} does not fit {N} nodes / {A} AUVs")
        self.with_cycles, self.with_backlog = layouts[n_in]

    def decide(self, state):
        if not state.new_tasks:
            return {}
        alpha = self.actor(state_vector(state, self.sc, self.with_cycles, self.with_backlog))
        self.alphas.append(alpha)
        return assignments_from_action(state, alpha)
