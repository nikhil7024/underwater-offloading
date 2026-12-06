# FIDELITY_M6 – Lyapunov drift-plus-penalty with an AUV energy virtual queue (A12 template, Q-TOP energy budget)
**Code:** `CODE/methods/lyapunov.py` → `LyapunovDPP(V, e_bat_j, mission_s, z0)` · **Written:** 2026-12-03 · **Tests:** `CODE/tests/test_methods_m5_m6.py` (pass) · **V trade-off:** `CODE/tests/m6_v_tradeoff.py` → `m6_v_tradeoff_output.txt` (validation seeds 0–4)
**Sources:**
- [A12] Wang Z., Lin, Ye, Fang, Han, "Joint Computation Offloading and Resource Allocation for Maritime MEC With Energy Harvesting", IEEE IoTJ 11(11), 2024. `LITERATURE/Joint_Computation_Offloading_and_Resource_Allocation_for_Maritime_MEC_With_Energy_Harvesting.pdf`
- [Q-TOP] Sun et al., "Q-TOP: Queue-Aware Task Offloading and Path Planning for Multi-UAV Assisted Vehicular Edge Computing Networks", IEEE TVT 75(11), Nov. 2026 (page header of the PDF; REVIEW_MATRIX corrected 3 Dec). `LITERATURE/Q-TOP_…pdf`

## The per-slot rule and what each term means
For each new task (arrival order) choose the route a with the smallest
`V·D(a) + Σ_r Q_r·w_r(a) + Σ_j Z_j·e_j(a)`, then book it.

| Term | Meaning | Unit | Source |
|---|---|---|---|
| V·D(a) | **penalty**: estimated delay of this task on route a (FCFS estimate from the backlog and the routes booked earlier in the slot) | s × V | Q-TOP objective = latency, drift-plus-penalty T_total + α·Δ (Eq. (31)); same as A12's −V·H with the sign of a cost (p.19904). Q-TOP's α on the drift equals 1/V here |
| Σ_r Q_r·w_r(a) | **drift of the real queues**: backlog Q_r (seconds of work waiting at resource r: node CPU, AUV modem, AUV CPU, buoy modem, buoy CPU, satellite link, cloud CPU) times the work w_r the route adds there | s² | A12 drift bound Eq. (20): Q·(arrivals − departures); departures do not depend on the decision. Q-TOP P2 (33): Σ Q·y |
| Σ_j Z_j·e_j(a) | **drift of the energy virtual queue** of AUV j: Z_j [J] times the energy the route charges to AUV j (receive, relay transmit, compute) | J² | A12 Eq. (18) and the Z·(c − E) term of Eq. (20) |
| Z_j(t+1) = max(Z_j + c_j − Ē, 0) | virtual queue update after each slot; c_j = AUV j hover energy over the slot + energy of the routes booked on it | J | A12 Eq. (18); c_j structure = Q-TOP Eq. (27) (exe + trans + propulsion) |
| Ē = E_bat·Δt / T_mission | per-slot energy budget | J/slot | Q-TOP Eq. (26) Ē_k = E_max/T; long-term constraint Eq. (28) |

Larger V → more weight on delay, less on queue/energy stability. A12 proves an [O(1/V), O(V)] objective–backlog trade-off.

## What was taken from the papers
| Item | Where | Our code |
|---|---|---|
| Virtual energy queue Z(t+1) = max[Z + c − E, 0] | A12 Eq. (18), p.19903 | `decide`, start of each slot |
| Lyapunov function ½(ΣZ² + ΣQ²) and drift bound | A12 Eqs. (19)–(20), p.19904 | the two drift terms of the cost |
| Drift-plus-penalty, minimise the bound per slot | A12 p.19904; Q-TOP Eqs. (31)–(33) | `cost = V·delay + drift_q + drift_z` |
| Penalty = latency | Q-TOP P1/P2 | estimated task delay |
| Energy of the mobile server includes propulsion | Q-TOP Eq. (27) | AUV hover energy (models.energy, MARES) + task energy |
| Per-slot budget E_max/T | Q-TOP Eq. (26) | `e_bar` |

## Deviations and why
| # | Papers | Here | Why |
|---|---|---|---|
| D1 | Q-TOP keeps the energy budget as a long-term **constraint** (29a) inside P2; it has no energy virtual queue | Budget enforced through A12's virtual queue Eq. (18) | The D4.1 prompt asks for "an energy virtual queue as in Q-TOP"; Q-TOP defines the budget (Eqs. 26–28) but the queue construction is A12's. Stated so the paper cites both correctly |
| D2 | A12 solves the per-slot problem in closed form (threshold rules, √Q CPU shares); Q-TOP uses a genetic algorithm over all vehicles' decisions jointly | Sequential greedy: one task at a time, exact minimum over its routes, then booked | Per-slot joint minimum is combinatorial; GA has its own tuning. Greedy is a known approximation of the per-slot problem. `[INFERENCE]`: may be weaker than the joint optimum |
| D3 | A12: queues of tasks (bits/tasks) at TUs and MISs; Q-TOP: task computation queues | Q_r = remaining work in **seconds** at every resource (from `State.backlog` + routes booked this slot) | Seconds make transmit and compute queues comparable; one unit for all resources |
| D4 | A12 maximises throughput; Q-TOP minimises latency | Latency (Q-TOP) | Our primary metric is deadline success; latency is the closest objective in the two papers |
| D5 | Q-TOP: UAVs move (movement is a decision); A12: vessels move | AUVs hover at fixed points; the AUV energy per slot = hover (15 W × 15 s = 225 J) + tasks | STUDY_PLAN D4 (fixed AUV positions) |
| D6 | A12: CPU shares, subchannel allocation, migration to the coastal BS are decisions | Route choice only (local, any AUV, buoy direct or via AUV, cloud direct or via AUV) | Engine: FCFS servers, no subchannels (native-variable rule: listed). Migration ≈ the cloud route |
| D7 | Energy harvesting e_k(t) ~ U[0, e_max] (A12) | None; fixed battery budget per slot | AUVs do not harvest in our scenario |
| D8 | No deadlines in the decision | Same; the simulator drops late tasks | Faithful |

## Missing parameters
| Parameter | Value used | Status |
|---|---|---|
| V | 1.0 default; swept 0–1000 | Tuning parameter (Day 6, validation seeds) |
| E_bat | 2.16·10⁶ J | PARAMETERS B.3 (MARES E_t) `[VERIFIED: CRUZ]` |
| T_mission | 24 h → Ē = 375 J/slot | `[ASSUMPTION]` – no mission length in PARAMETERS |
| Initial Z | 0 | as A12/Q-TOP (Z(0) = 0) |

## Hand test (3-node scenario, `test_methods_m5_m6.py`)
| Case | Hand decision (node0, node1, node2) | Code |
|---|---|---|
| V = 100, Z = 0 | buoy-direct, AUV, buoy-direct (node2 cost 3164.6) | same; estimated delays = simulated delays (15.4439, 16.3819, 29.5159 s) |
| V = 1, Z = 0 | buoy-direct, AUV, **local** (drift 207 s² on the busy modems outweighs 33 s of delay) | same |
| V = 100, Z₀ = 10⁶ J | buoy-direct, **buoy-direct**, local (AUV avoided) | same |
| Ē = 200 J/slot | Z(1) = 225 + 11.9608 − 200 = 36.9608 J; Z(2) = 61.9608 J | same |

## V trade-off (validation seeds 0–4, default M; NOT results)
| V | success (Ē 375) | success (Ē 240) | max Z (Ē 240) |
|---|---|---|---|
| 0 | 94.5 % | 97.4 % | 64.6 J |
| 1 | 95.2 % | 97.8 % | 54.6 J |
| 100 | 97.9 % | 98.7 % | 57.3 J |
| 1000 | 99.2 % | 99.0 % | 55.9 J |
Larger V raises deadline success and stops cloud use (cloud share 3 % → 0 % at V ≥ 100). The energy queue never fills at Ē = 375 J/slot and stays below 65 J at 240 J/slot: AUV task energy (~1000 J per run for 5 AUVs) is small next to hover (22,500 J), so the energy term has little leverage in our setting `[INFERENCE]`. Not explained yet: at small V the tight budget gives higher success than the default one (97.4 vs 94.5 % at V = 0).

## Home-setting check (D6.1, 3 Dec) – partial
A12's own setting (RF maritime links, energy harvesting, throughput objective) cannot be rebuilt in our simulator, so the check tests the trend the theory predicts ([O(1/V), O(V)], A12 §IV; Q-TOP Theorem 2) in our default scenario, validation seeds 0–4 (`CODE/experiments/home_checks_m5_m6.py`, `RESULTS/home_checks/m5_m6_m6.txt`):

| V | avg total backlog [s] | mean est. delay [s] | success |
|---|---|---|---|
| 0.01 | 724.2 | 61.00 | 94.7 % |
| 1 | 724.4 | 60.55 | 95.2 % |
| 10 | 741.1 | 59.75 | 96.2 % |
| 100 | 794.9 | 60.05 | 97.9 % |
| 1000 | 813.6 | 60.33 | 99.2 % |
| 10⁴ | 814.6 | 60.44 | 99.1 % |

**Backlog grows with V (+12 %): matches.** **The penalty (estimated delay) does not fall steadily** (61.0 → 59.8 → 60.4 s, < 2 % change): not reproduced. Likely causes `[INFERENCE]`: (i) the per-slot problem is solved greedily one task at a time (D2), not jointly; (ii) the default load is overloaded (ρ > 1), where many tasks are dropped and the delay estimate is bounded by the deadline. Deadline success, our primary metric, does rise with V (94.7 → 99.2 %).
Tuning (D6.2, validation seeds 0–9): V = 1000 chosen (99.46 % success) – at the edge of the grid.

## Why M6 uses the most energy (progress review #7, 3 Dec) – faithful, not a bug
Validation seeds 0–9, default scenario with per-task c_b, V = 1000 (`RESULTS/tuning/m6_energy_mechanism.txt`, script in the file header) [CALC]:

| method | total kJ | node transmit kJ | total − AUV hover kJ | AUV uploads / run | to a non-nearest AUV | uplinks > 1 km | uplink distance 25/50/75 % [m] |
|---|---|---|---|---|---|---|---|
| M3 greedy | 31.95 | 7.64 | 9.45 | 74.4 | 0.0 % | 28.2 % | 563 / 797 / 1012 |
| M5 MCMF | 31.10 | 6.83 | 8.60 | 70.5 | 37.4 % | 42.8 % | 697 / 952 / 1405 |
| M6 Lyapunov | 47.76 | 23.39 | 25.26 | 76.0 | 71.1 % | 74.1 % | 987 / 1641 / 2356 |

Mechanism: the drift term rewards spreading work over the servers' queues, so M6 sends 71 % of its AUV uploads past the nearest AUV. Node transmit energy is not in M6's cost: A12 puts the virtual energy queue on the servers (constraint C1, one queue per MIS, Eq. (18)) and Q-TOP on the UAVs (Eq. (26)), and our Z queue follows them (AUV-side energy). The step-shaped EVO power tiers (2.8 W ≤ 1 km, 8 W ≤ 2 km, 35 W ≤ 3.5 km) amplify the effect: 74 % of M6's uplinks are above 1 km vs 28 % for M3. This is reported in the results as a property of the method family under per-server energy budgets, not corrected.



## Behaviour at the tuned V (4 Dec 2026, review_1 #1 and #11)
At V = 1000 the delay term outweighs the queue term, and the energy virtual queue **never becomes active**: Z_j(t) = 0 in every slot of the 10 validation runs and the 20 S1 evaluation runs (`RESULTS/S1/m6_vs_m3all.txt`), because Ē = 375 J/slot (2.16 MJ over the assumed 24 h) exceeds hover (225 J/slot) plus AUV task energy in every slot. M6 then behaves like M3-all (greedy over any AUV, same candidate list): same success on every validation seed; same route for 85.2 % and same outcome for 99.6 % of S1 tasks. Its high success and ~3× energy relative to M3 come from the route set (any AUV), not from the Lyapunov terms. A smaller V or a tighter budget would let the drift/energy terms act; V was tuned on success only, so this was not tested.
