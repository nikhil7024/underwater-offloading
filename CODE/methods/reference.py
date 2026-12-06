"""M1 local-only and M2 nearest-AUV full offload (STUDY_PLAN §3, reference policies; no source paper).
Fidelity notes: CODE/methods/FIDELITY_M1.md, FIDELITY_M2.md."""
from __future__ import annotations

from sim import Assignment, Method


class LocalOnly(Method):
    """M1: every task runs on its own node's MCU."""
    name = "M1 local-only"

    def decide(self, state):
        return {t.id: Assignment("local") for t in state.new_tasks}


class NearestAUV(Method):
    """M2: every task is uploaded in full to the AUV nearest to its node and computed there."""
    name = "M2 nearest-AUV"

    def decide(self, state):
        return {t.id: Assignment("auv", auv=int(state.nearest_auv[t.node])) for t in state.new_tasks}
