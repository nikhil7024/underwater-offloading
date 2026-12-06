"""M5: the MCMF heuristic of [A2] Liang et al., "GDSG: Graph Diffusion-Based Solution Generator for Optimization
Problems in MEC Networks", IEEE TMC 24(10):10264–, 2025, DOI 10.1109/TMC.2025.3568248.
Fidelity note: CODE/methods/FIDELITY_M5.md.

A2 (§II-B/C, Eqs. (4)–(7), p.10267; heuristic §V-A, p.10272):
  edge costs   local      C_l = α·τ_l + (1−α)·E_l                                    Eq. (4)
               upload     C_t = α·I/r + (1−α)·P_t·I/r                                Eq. (5)
               execution  C_o = α·V/F + (1−α)·P_e·V/F  (server fully allocated)      Eq. (6)
  problem      min Σ (1−D)·C_l + D·(C_t + C_o/A)  s.t. one target per user, Σ_k A ≤ 1 per server   Eq. (7)
  heuristic    "a heuristic is used to allocate computational resources" A_i = V_i / Σ V_j (servers' incoming
               edges) "by applying additional randomness"; with A fixed the costs are fixed and the offloading
               decision is a min-cost max-flow (flow = number of tasks); repeat with new random A, keep the best.
Here, per slot: users = tasks arriving now; servers = AUVs and the buoy (single-hop edges: node->AUV, node->buoy
direct); costs from the simulator's own route preview (State.plan: service times and stage energies) and current
backlog; the best of `n_init` random draws is chosen by an FCFS estimate of the real objective (Σ α·delay +
(1−α)·energy) over the slot's tasks.
"""
from __future__ import annotations

import itertools

import numpy as np

from sim import Assignment, Method

from .common import estimate_finish, free_times
from .mcmf import MinCostFlow


def _branch(plan):
    return plan[0] if plan else None


class A2MCMF(Method):
    name = "M5 MCMF (A2)"

    def __init__(self, alpha=0.5, n_init=10, seed=0, use_backlog=True):
        """alpha: delay weight in [0, 1] (A2 α_i; per user in A2, one value here [ASSUMPTION]).
        n_init: random resource-allocation draws per slot (A2 does not state the number [ASSUMPTION]).
        use_backlog: add current queue waits to the delay terms (deviation D3 in FIDELITY_M5.md)."""
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha in [0, 1]")
        self.alpha, self.n_init, self.seed, self.use_backlog = float(alpha), int(n_init), seed, use_backlog

    def reset(self, scenario, cfg):
        self.rng = np.random.default_rng(self.seed)
        self.n_auvs = scenario.n_auvs
        self.log = []                                     # per slot: draws, chosen objective (tests/logs)

    # ------------------------------------------------------------------ candidate edges (A2: user -> server)
    def candidates(self, state, task):
        """[(server_key, Assignment)], server_key None for local. Only single-hop edge servers (A2 has no relay)."""
        out = [(None, Assignment("local"))]
        for j in range(self.n_auvs):
            out.append((("auv", j), Assignment("auv", auv=j)))
        out.append((("buoy",), Assignment("buoy", via="direct")))
        return out

    def _edge_terms(self, state, task, a, free):
        """Split one route into A2's terms: (delay_tx, energy_tx, delay_exec, energy_exec, wait_exec, V_cycles)."""
        br = state.plan(task, a)
        if br is None:
            return None
        stages = _branch(br)
        t = state.t_s
        if a.target == "local":
            st = stages[0]
            wait = max(free.get(st.resource, t) - t, 0.0) if self.use_backlog else 0.0
            return dict(local=True, d=wait + st.service_s, e=sum(st.energy_j.values()))
        up, ex = stages[0], stages[-1]
        w_up = max(free.get(up.resource, t) - t, 0.0) if self.use_backlog else 0.0
        w_ex = max(free.get(ex.resource, t) - t, 0.0) if self.use_backlog else 0.0
        return dict(local=False, d_t=w_up + up.service_s + up.prop_after_s, e_t=sum(up.energy_j.values()),
                    d_o=ex.service_s, e_o=sum(ex.energy_j.values()), w_o=w_ex)

    # ------------------------------------------------------------------ one draw: costs -> MCMF -> assignment
    def _solve_for_shares(self, tasks, terms, shares):
        """Build the A2 flow graph for fixed shares and return ({task_id: option index}, separable cost)."""
        al = self.alpha
        n_t = len(tasks)
        servers = sorted({k for opts in terms for (k, _) in opts if k is not None})
        sid = {k: i for i, k in enumerate(servers)}
        # nodes: 0 source, 1..n_t tasks, then one local node per task, then servers, then sink
        S, base_loc = 0, 1 + n_t
        base_srv = base_loc + n_t
        T = base_srv + len(servers)
        g = MinCostFlow(T + 1)
        edge_of = {}
        for i in range(n_t):
            g.add_edge(S, 1 + i, 1, 0.0)
            g.add_edge(base_loc + i, T, 1, 0.0)
            for o, (k, x) in enumerate(terms[i]):
                if k is None:
                    c = al * x["d"] + (1 - al) * x["e"]                                    # Eq. (4)
                    e = g.add_edge(1 + i, base_loc + i, 1, c)
                else:
                    A = shares[(i, k)]
                    c = (al * x["d_t"] + (1 - al) * x["e_t"]                              # Eq. (5)
                         + (al * x["d_o"] + (1 - al) * x["e_o"]) / A                       # Eq. (6)/(7): C_o / A
                         + al * x["w_o"])                                                  # queue wait (D3)
                    e = g.add_edge(1 + i, base_srv + sid[k], 1, c)
                edge_of[(i, o)] = (e, c)
        for k in servers:
            g.add_edge(base_srv + sid[k], T, n_t, 0.0)
        flow, cost = g.run(S, T)
        assert flow == n_t, "every task must get exactly one target (A2: max flow = number of tasks)"
        choice = {}
        for (i, o), (e, c) in edge_of.items():
            if g.flow(e) == 1:
                choice[i] = o
        return choice, cost

    def random_shares(self, tasks, terms):
        """A2 §V-A: A_i = V_i / Σ V_j over the server's incoming edges, 'with additional randomness'.
        Here w_ik = V_i · u_ik, u ~ U(0, 1) [ASSUMPTION: A2 does not print the form of the randomness]."""
        incoming = {}
        for i, opts in enumerate(terms):
            for k, _ in opts:
                if k is not None:
                    incoming.setdefault(k, []).append(i)
        shares = {}
        for k, idx in incoming.items():
            w = np.array([tasks[i].cycles for i in idx]) * self.rng.uniform(0.0, 1.0, len(idx))
            w = np.maximum(w, 1e-12)
            for i, wi in zip(idx, w / w.sum()):
                shares[(i, k)] = float(wi)
        return shares

    def objective(self, state, tasks, assignments):
        """FCFS estimate of Σ α·delay + (1−α)·energy if `assignments` are made in task order (used to pick the
        best draw and by the brute-force test)."""
        free = free_times(state)
        total = 0.0
        for task, a in zip(tasks, assignments):
            br = state.plan(task, a)
            if br is None:
                return float("inf")
            fin, upd = estimate_finish(state, br, free)
            free.update(upd)
            energy = sum(sum(st.energy_j.values()) for b in br for st in b)
            total += self.alpha * (fin - task.arrival_s) + (1 - self.alpha) * energy
        return total

    def decide(self, state):
        tasks = list(state.new_tasks)
        if not tasks:
            return {}
        free = free_times(state)
        terms, opts_all = [], []
        for task in tasks:
            opts = []
            for k, a in self.candidates(state, task):
                x = self._edge_terms(state, task, a, free)
                if x is not None:
                    opts.append((k, x, a))
            opts_all.append(opts)
            terms.append([(k, x) for k, x, _ in opts])
        best = None
        draws = []
        for _ in range(self.n_init):
            shares = self.random_shares(tasks, terms)
            choice, sep_cost = self._solve_for_shares(tasks, terms, shares)
            asg = [opts_all[i][choice[i]][2] for i in range(len(tasks))]
            obj = self.objective(state, tasks, asg)
            draws.append(dict(shares=shares, choice=choice, separable_cost=sep_cost, objective=obj))
            if best is None or obj < best[0] - 1e-12:
                best = (obj, asg)
        self.log.append(dict(slot=state.slot, draws=draws, best=best[0], terms=terms, opts=opts_all))
        return {t.id: a for t, a in zip(tasks, best[1])}

    # ------------------------------------------------------------------ test helper
    def brute_force(self, state, tasks):
        """Exhaustive search over all candidate combinations with the same FCFS objective (small cases only)."""
        opts = [[a for _, a in self.candidates(state, t) if state.plan(t, a) is not None] for t in tasks]
        best = (float("inf"), None)
        for combo in itertools.product(*opts):
            v = self.objective(state, tasks, combo)
            if v < best[0] - 1e-12:
                best = (v, combo)
        return best
