"""M6: Lyapunov drift-plus-penalty offloading with an AUV energy virtual queue.
Template: [A12] Wang Z., Lin, Ye, Fang, Han, "Joint Computation Offloading and Resource Allocation for Maritime MEC
With Energy Harvesting", IEEE IoTJ 11(11), 2024: virtual energy queue Eq. (18), Lyapunov function Eq. (19), drift
bound Eq. (20), drift-plus-penalty (p.19904). Energy budget and latency objective: [Q-TOP] Sun et al., IEEE TVT
75(11), 2026: per-slot budget E_k = E_max/T Eq. (26), UAV energy incl. propulsion Eq. (27), long-term budget Eq. (28),
drift-plus-penalty with latency Eqs. (31)–(33).
Fidelity note: CODE/methods/FIDELITY_M6.md.

Per slot t, tasks in arrival order; for task i choose the route a that minimises
    V · D_i(a)                                    penalty: estimated delay of task i (Q-TOP objective: latency)
  + Σ_r Q_r(t) · w_r(a)                           drift of the real queues: backlog Q_r [s] at each resource r
                                                  times the work w_r [s] the route adds there (A12 Eq. (20) terms
                                                  Q·(arrivals − departures); departures do not depend on a)
  + Σ_j Z_j(t) · e_j(a)                           drift of the energy virtual queues (A12 Eq. (18)/(20)):
                                                  Z_j [J] times the energy e_j [J] the route costs AUV j
then book the route (Q_r grows by w_r). After the slot:
    Z_j(t+1) = max(Z_j(t) + c_j(t) − Ē, 0)        A12 Eq. (18), with c_j = AUV j hover energy over the slot +
                                                  energy of the routes booked on AUV j (Q-TOP Eq. (27) structure)
    Ē = E_bat · Δt / T_mission                    Q-TOP Eq. (26): E_max / T, T = mission length in slots
V trades delay (large V) against queue/energy stability (small V); A12 proves an [O(1/V), O(V)] trade-off.
"""
from __future__ import annotations

import numpy as np

from models import energy as en
from sim import Assignment, Method

from .common import estimate_finish, free_times

AUV_COMPONENTS = ("auv_rx", "auv_tx", "server_compute_auv")


def auv_energy_by_auv(branches):
    """{AUV index: J} that a route charges to AUVs (stages on ('chan', j) or ('cpu_auv', j))."""
    out = {}
    for br in branches:
        for st in br:
            if st.resource[0] in ("chan", "cpu_auv"):
                j = st.resource[1]
                out[j] = out.get(j, 0.0) + sum(v for k, v in st.energy_j.items() if k in AUV_COMPONENTS)
    return out


class LyapunovDPP(Method):
    name = "M6 Lyapunov DPP (A12/Q-TOP)"

    def __init__(self, V=1.0, e_bat_j=2.16e6, mission_s=24 * 3600.0, z0=0.0):
        """V [s]: penalty weight. e_bat_j: AUV battery energy (MARES E_t, PARAMETERS B.3 [CRUZ]).
        mission_s: mission length over which the battery is budgeted [ASSUMPTION: 24 h; Q-TOP's T].
        z0: initial virtual queue (0 in A12/Q-TOP; other values only for tests)."""
        self.V, self.e_bat, self.mission_s, self.z0 = float(V), float(e_bat_j), float(mission_s), float(z0)

    def reset(self, scenario, cfg):
        A = scenario.n_auvs
        self.dt = cfg["slot_s"]
        self.e_bar = self.e_bat * self.dt / self.mission_s                    # Q-TOP Eq. (26)
        e = cfg["energy"]
        auv = getattr(en, e["auv_model"])
        sw = en.EnergySwitches(**e["switches"])
        self.hover_j = float(en.hover_power_w(e["v_current_mps"], auv, sw)) * self.dt   # models.energy (F11/F12)
        self.Z = np.full(A, self.z0)
        self.c_prev = None
        self.z_history, self.decisions = [self.Z.copy()], []

    def candidates(self, state, task):
        A = len(self.Z)
        j0 = int(state.nearest_auv[task.node])
        out = [Assignment("local")]
        out += [Assignment("auv", auv=j) for j in range(A)]
        out += [Assignment("buoy", via="direct"), Assignment("buoy", auv=j0, via="auv"),
                Assignment("cloud", via="direct"), Assignment("cloud", auv=j0, via="auv")]
        return out

    def decide(self, state):
        if self.c_prev is not None:                                          # A12 Eq. (18), previous slot
            self.Z = np.maximum(self.Z + self.c_prev - self.e_bar, 0.0)
            self.z_history.append(self.Z.copy())
        c = np.full(len(self.Z), self.hover_j)                               # hover energy of this slot
        free = free_times(state)
        t = state.t_s
        out = {}
        for task in state.new_tasks:
            best = None
            for a in self.candidates(state, task):
                br = state.plan(task, a)
                if br is None:
                    continue
                fin, upd = estimate_finish(state, br, free)
                delay = fin - task.arrival_s
                drift_q = sum(max(free.get(st.resource, t) - t, 0.0) * st.service_s for b in br for st in b)
                e_auv = auv_energy_by_auv(br)
                drift_z = sum(self.Z[j] * ej for j, ej in e_auv.items())
                cost = self.V * delay + drift_q + drift_z
                if best is None or cost < best[0] - 1e-12:
                    best = (cost, a, upd, e_auv, dict(delay=delay, drift_q=drift_q, drift_z=drift_z))
            cost, a, upd, e_auv, parts = best
            free.update(upd)
            for j, ej in e_auv.items():
                c[j] += ej
            out[task.id] = a
            self.decisions.append(dict(slot=state.slot, task=task.id, assignment=a, cost=cost, **parts))
        self.c_prev = c
        return out
