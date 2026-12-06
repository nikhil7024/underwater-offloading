# FIDELITY_M3 – Greedy minimum-delay tier choice (heuristic)
**Code:** `CODE/methods/greedy.py` → `GreedyMinDelay`, helper `CODE/methods/common.py` · **Written:** 2026-12-03 · **Test:** `CODE/tests/test_methods.py::test_m3_greedy` (pass)

## What it is
Each slot, tasks are handled in arrival order. For each task, six candidate routes are previewed with the simulator's own `State.plan` (no formula re-implemented):
1. local · 2. nearest AUV · 3. buoy, direct link · 4. buoy, relayed by the nearest AUV · 5. cloud, direct · 6. cloud, relayed.
For each feasible route the finish time is estimated FCFS from the current backlog of every resource plus the routes already chosen in this slot. The earliest finish wins; ties go to the earlier candidate in the list (local first, fewer hops first). The chosen route's resource use is booked before the next task.

## Source
None: our heuristic (STUDY_PLAN §3, "Greedy minimum-delay tier choice"). It generalises the local-vs-nearest-AUV greedy in `CODE/tests/scenario_checks.py` to all tiers.

## Decision variables
Target tier and route (direct or relayed). It does **not** choose transmit power (always the EVO range tier – a higher level only costs energy while the rate is capped), the offloaded fraction (always full) or a non-nearest AUV. These are design choices of the heuristic, not deviations from a paper.

## Known limitations (stated, not fixed)
- **Downstream backlog is partial:** a resource only shows tasks already queued at it, not tasks still in flight towards it (e.g. a task uploading to an AUV is not yet in that AUV's CPU queue). So estimates can be optimistic under load.
- **Ignores the drop rule and energy:** it minimises estimated finish time even if every option misses the deadline, and it never trades delay for energy.
- **Same tuning budget:** M3 has no parameters, so it needs no tuning (STUDY_PLAN §3 fairness rule).

## Parameters it depends on
The same as the simulator (PARAMETERS B.1–B.6). Routes via the buoy and cloud use f_buoy = 5.2·10⁹ cycles/s `[ASSUMPTION]` (B.5), f_cloud = 50·10⁹ `[VERIFIED: ZHAO]`, R_sat = 0.1 Mbit/s `[VERIFIED: ROSTE]`.

## Hand check (3-node scenario A, all tasks in slot 0)
| Task | Options (estimated finish, s) | Choice | Hand finish | Simulator |
|---|---|---|---|---|
| 0 | local 33.333 · AUV 16.382 · buoy direct 15.444 · cloud direct 17.108 · relayed > 29 | buoy, direct | 15.443925 | 15.443925 |
| 1 | AUV 16.382 · buoy direct (waits 14.388) 29.832 · local 33.333 | AUV | 16.381856 | 16.381856 |
| 2 | AUV (waits) 30.444 · buoy direct (waits) 29.516 · cloud direct 31.180 · local 33.333 | buoy, direct | 29.515869 | 29.515869 |
Greedy's own estimates equal the realised finish times here (nothing else in flight).
Task 0's direct link is 1006 m → 8 W tier; node transmit energy (8 + 2.8 + 2.8) W × 14.3885 s matches.

## Sanity run (validation seeds 0–9 only; not a result)
`CODE/tests/methods_sanity_validation_output.txt`: success 96.8 % vs 54.3 % (M1) and 34.5 % (M2) at λ 1.0, c_b 10⁴. M3 sends 57 % of tasks local. These seeds were used for choosing defaults and must not be reported.


## M3-all: the same rule over any AUV (added 4 Dec 2026, review_1 #1)
**Code:** `CODE/methods/greedy.py` → `GreedyMinDelayAll` (key `M3all` in `methods.ALL`).
**Why:** at its tuned V = 1000, M6 (Lyapunov) gave exactly M3's success plus the gain of using any AUV; the reviewer showed that M6 behaves like a greedy rule over all AUVs. M3's route set (nearest AUV only) was not stated in the paper. M3-all separates the route-set effect from M6's queue and energy terms.
**Candidates:** exactly M6's list (`LyapunovDPP.candidates`): local · every AUV j · buoy direct · buoy via nearest AUV · cloud direct · cloud via nearest AUV. Same FCFS estimate and tie rule as M3. No parameters, so no tuning.
**Check (`CODE/experiments/check_m6_vs_m3all.py` → `RESULTS/S1/m6_vs_m3all.txt`):** validation seeds 0–9: M3 95.44 % / 9.45 kJ, M3-all 98.12 % / 25.16 kJ, M6 98.12 % / 25.26 kJ (energy excl. AUV hover), same success on 10 of 10 seeds. Evaluation seeds 1000–1019 (λ 1.0): same route for 85.2 % of tasks, same outcome for 99.6 %; 73.5 % of M3-all's AUV uploads go to a non-nearest AUV (M3: 0 %).
**Experiments:** added to S1 (full re-run, `run_S1.py`) and S2–S5 (`run_M3all.py`, other methods unchanged).
