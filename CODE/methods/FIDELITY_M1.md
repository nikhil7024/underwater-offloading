# FIDELITY_M1 – Local-only (reference)
**Code:** `CODE/methods/reference.py` → `LocalOnly` · **Written:** 2026-12-03 · **Test:** `CODE/tests/test_methods.py::test_m1_local_only` (pass)

## What it is
Every task runs on its own node's MCU, FCFS. No offloading, no radio use.

## Source
None. A reference policy (STUDY_PLAN §3). Nothing is taken from a paper, so there are no deviations from one.

## Decision variables
None.

## Parameters it depends on (all through the simulator)
| Parameter | Value | Status in PARAMETERS.md |
|---|---|---|
| Node CPU f_node | 60·10⁶ cycles/s | `[ASSUMPTION]` (B.5: A8's small-vehicle CPU; host clock not printed by AQN/PRO) |
| Node run power | 0.1584 W at 60 MHz | `[VERIFIED: ST DS11532 Table 25]` + V = 3.3 V `[ASSUMPTION]` |
| c_b, task size, deadline, slot | 10⁴, MSMU→[1e5, 3e5] bit, 120 s, 15 s | c_b default chosen after seeing outcomes (review #5); slot length `[ASSUMPTION]` |

## Hand check (3-node scenario A)
Each node has one task: finish = 2·10⁹ / 60·10⁶ = 33.333 s for all three; node energy 3 × 0.1584 W × 33.333 s = 15.84 J. Simulator: identical (see `test_methods_output.txt`).

## Notes
With no inter-cell interference model, offloading policies are favoured against M1 (review #9, open: PARAMETERS §E-6).
