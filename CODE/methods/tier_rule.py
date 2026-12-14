"""M4: the target-selection rule of [A14] Chen, Cai, Zhang, Ocean Engineering 297:117109, 2024, §3 (p.3).
Fidelity note: CODE/methods/FIDELITY_M4.md.

A14 §3: gamma1 = min_j ||P_CH_i - P_AUV_j||, gamma2 = min_k ||P_CH_i - P_Buoy_k||.
  gamma1 <= gamma2               -> nearest AUV j
  gamma1 >  gamma2 and a_i <  eta -> nearest buoy k (direct CH -> buoy link, A14 Eq. (13))
  a_i >= eta                     -> LEO satellite via the nearest buoy k
a_i is the task's complexity factor in cycles per bit (A14 Eq. (10): T_com = l_i a_i / tau_AUV).
eta ("maximum complexity factor of buoys receiving the offloading tasks") is NOT reported in A14 -> parameter.
"""
from __future__ import annotations

import math

import numpy as np

from sim import Assignment, Method


def a14_target(gamma1, gamma2, a_i, eta):
    """A14 §3 rule. The case gamma1 <= gamma2 with a_i >= eta is read as AUV ((our reading): the AUV clause comes
    first and each CH has exactly one target, sum of indicators = 1)."""
    if gamma1 <= gamma2:
        return "auv"
    # a_i = cycles/bits carries float round-off (1e4*Z/Z may give 9999.999...): values within 1e-9 count as equal
    below = a_i < eta and not math.isclose(a_i, eta, rel_tol=1e-9)
    return "buoy" if below else "cloud"


class A14TierRule(Method):
    name = "M4 A14 tier rule"

    def __init__(self, eta):
        if eta is None:
            raise ValueError("eta is not reported in A14; pass it explicitly (FIDELITY_M4.md)")
        self.eta = float(eta)

    def reset(self, scenario, cfg):
        self.d_na = scenario.d_node_auv          # geometry only (3-D distances, m)
        self.d_nb = scenario.d_node_buoy         # one buoy in our scenarios -> gamma2 = this distance

    def decide(self, state):
        out = {}
        for t in state.new_tasks:
            n = t.node
            j = int(np.argmin(self.d_na[n]))
            tgt = a14_target(float(self.d_na[n, j]), float(self.d_nb[n]), t.cycles / t.bits, self.eta)
            out[t.id] = Assignment("auv", auv=j) if tgt == "auv" else Assignment(tgt, via="direct")
        return out
