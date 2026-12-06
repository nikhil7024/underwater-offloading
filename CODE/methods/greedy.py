"""M3 greedy minimum-delay tier choice (STUDY_PLAN §3; heuristic, no source paper).
Fidelity note: CODE/methods/FIDELITY_M3.md.
Two route sets (review_1 #1, 4 Dec): GreedyMinDelay (M3) may use only the NEAREST AUV; GreedyMinDelayAll (M3-all)
may use ANY AUV, with exactly the candidate list of M6 (methods/lyapunov.py), so the two differ only in the cost.

Each slot, tasks are taken in arrival order (task id). For each task every candidate route is previewed with
State.plan and its finish time estimated FCFS from the current backlog plus the routes already chosen in this slot
(methods/common.estimate_finish). The earliest estimated finish wins; ties go to the first candidate in CANDIDATES
(local first, then fewer hops). The chosen route's resource use is then booked for the next task in the slot.
"""
from __future__ import annotations

from sim import Assignment, Method

from .common import estimate_finish, free_times


class GreedyMinDelay(Method):
    name = "M3 greedy min-delay"

    @staticmethod
    def candidates(state, task):
        j = int(state.nearest_auv[task.node])
        return [Assignment("local"),
                Assignment("auv", auv=j),
                Assignment("buoy", via="direct"),
                Assignment("buoy", auv=j, via="auv"),
                Assignment("cloud", via="direct"),
                Assignment("cloud", auv=j, via="auv")]

    def reset(self, scenario, cfg):
        self.last_estimates = {}          # task id -> estimated finish (kept for tests and logs)

    def decide(self, state):
        free = free_times(state)
        out = {}
        for task in state.new_tasks:
            best = None
            for a in self.candidates(state, task):
                br = state.plan(task, a)
                if br is None:                      # infeasible link
                    continue
                fin, upd = estimate_finish(state, br, free)
                if best is None or fin < best[0] - 1e-12:
                    best = (fin, a, upd)
            fin, a, upd = best                      # "local" is always feasible
            free.update(upd)
            out[task.id] = a
            self.last_estimates[task.id] = fin
        return out


class GreedyMinDelayAll(GreedyMinDelay):
    """M3-all: same rule as M3, but every AUV is a candidate (the route set of M6, LyapunovDPP.candidates).
    Added after review_1 #1: at V = 1000 M6 behaves like this rule, so M3-all separates the effect of the
    route set (nearest vs any AUV) from the effect of M6's queue and energy terms."""
    name = "M3-all greedy min-delay (any AUV)"

    def reset(self, scenario, cfg):
        super().reset(scenario, cfg)
        self.n_auvs = scenario.n_auvs

    def candidates(self, state, task):
        A = self.n_auvs
        j0 = int(state.nearest_auv[task.node])
        out = [Assignment("local")]
        out += [Assignment("auv", auv=j) for j in range(A)]
        out += [Assignment("buoy", via="direct"), Assignment("buoy", auv=j0, via="auv"),
                Assignment("cloud", via="direct"), Assignment("cloud", auv=j0, via="auv")]
        return out
