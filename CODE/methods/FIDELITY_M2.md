# FIDELITY_M2 – Nearest-AUV full offload (reference)
**Code:** `CODE/methods/reference.py` → `NearestAUV` · **Written:** 2026-12-03 · **Test:** `CODE/tests/test_methods.py::test_m2_nearest_auv` (pass)

## What it is
Every task is uploaded in full to the AUV nearest its node (3-D distance) and computed on that AUV's CPU. Transmit power = EVO range tier.

## Source
None. A reference policy (STUDY_PLAN §3). The "nearest AUV" choice is the same as the first clause of A14's rule (FIDELITY_M4), but M2 does not take anything else from A14.

## Decision variables
None (AUV fixed = nearest; no power choice; no split).

## Parameters it depends on
| Parameter | Value | Status in PARAMETERS.md |
|---|---|---|
| Link rate | min(Shannon, 0.86875·B) = 13.9 kbit/s | Q1 decision; cap `[VERIFIED: EVO]`; scaling with B `[ASSUMPTION]` (review #12) |
| Channel access | one half-duplex FCFS modem per AUV, no MAC | `[ASSUMPTION: optimistic]` (B.6) |
| AUV CPU | 1.5·10⁹ cycles/s | `[VERIFIED: A8 Table 2]` |
| Server energy | κ = 10⁻²⁸ | `[DATASET: MSMU]`; server idle power not modelled (UNKNOWN) |

## Hand check (3-node scenario A, one AUV, all tasks in slot 0)
TX = 2e5/13 900 = 14.3885 s; finish = TX + 0.6600 + 1.3333 = 16.3819 s; 2TX + 0.6600 + 1.3333 = 30.7703 s; 3TX + 0.3334 + 1.3333 = 44.8322 s (queued on the shared modem). Simulator: identical.

## Infeasible links
If the nearest AUV is beyond 3500 m the task fails at once (the simulator records "infeasible"). The worst-case node→AUV horizontal distance is 1368 m in M, 1647 m in S and 1305 m in L [CALC: scenario_checks.py §1], far below 3500 m, so this does not occur in our scales.
