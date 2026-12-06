# FIDELITY_M5 – MCMF heuristic (A2)
**Code:** `CODE/methods/a2_mcmf.py` → `A2MCMF(alpha, n_init, seed, use_backlog)`; solver `CODE/methods/mcmf.py` · **Written:** 2026-12-03 · **Tests:** `CODE/tests/test_methods_m5_m6.py` (8/8 pass; output in `test_methods_m5_m6_output.txt`)
**Source:** [A2] Liang et al., "GDSG: Graph Diffusion-Based Solution Generator for Optimization Problems in MEC Networks", IEEE TMC 24(10):10264–, 2025, DOI 10.1109/TMC.2025.3568248. Full text: `LITERATURE/GDSG_Graph_Diffusion-Based_Solution_Generator_for_Optimization_Problems_in_MEC_Networks.pdf`. A2 uses the heuristic (its "HEU" baseline, §V-E) to label training data; we use it as a method.

## What was taken from the paper
| Item | A2 | Where | Our code |
|---|---|---|---|
| Bipartite graph | users → servers, edge only where the user can reach the server | §II-A | per slot: new tasks → {local, each AUV, buoy}; infeasible links have no edge |
| Local cost | C_l = α·τ_l + (1−α)·E_l | Eq. (4), p.10267 | `_edge_terms` + `_solve_for_shares` (delay and energy from `State.plan`) |
| Upload cost | C_t = α·I/r + (1−α)·P_t·I/r | Eq. (5), p.10267 | airtime + propagation; node transmit + receiver energy |
| Execution cost | C_o = α·V/F + (1−α)·P_e·V/F, divided by the CPU share A | Eqs. (6)–(7), p.10267 | server CPU time and κ f² C energy, divided by A |
| Problem | min Σ (1−D)C_l + D(C_t + C_o/A); one target per user; Σ A ≤ 1 per server | Eq. (7a–d), p.10267 | one target per task; shares sum to 1 per server |
| Heuristic | random resource allocation "A_i = V_i / Σ V_j … by applying additional randomness" → costs fixed → min-cost max-flow (flow = number of tasks) → repeat, keep the best | §V-A, p.10272 | `random_shares` → `_solve_for_shares` (MCMF) → best of `n_init` draws |
| MCMF optimality for fixed A | exact | §V-A | checked: MCMF = brute force on every draw (max diff 1.4·10⁻¹⁴) |

## Deviations and why
| # | A2 | Here | Why |
|---|---|---|---|
| D1 | CPU share A is a decision that is **executed** (server splits its CPU) | A is used only to cost the edges (the heuristic's role in A2); the simulator executes FCFS | Engine has no processor sharing yet (STUDY_PLAN §3 native-variable rule: listed as a deviation). Consequence: the share that made an edge cheap is not delivered; tasks wait in order instead |
| D2 | The best draw is picked by A2's true cost (7) with the drawn A | Picked by an FCFS estimate of Σ α·delay + (1−α)·energy over the slot's tasks (`objective`) | Matches what our simulator will do (D1) |
| D3 | Static snapshot, no queues | `use_backlog=True` adds the current waiting time at the upload modem and the server to the delay terms | Per-slot use in a queueing system; without it M5 would be blind to backlog (unfair). Switchable for the ablation |
| D4 | Costs rounded to 3 decimals and scaled by 1000 (integer MCMF) | Float costs | Our solver accepts real costs; rounding changes nothing at 3 decimals |
| D5 | Uplink rate from SINR with same-server interference (OMA) | Common acoustic model: rate capped at 13.9 kbit/s, no interference; the shared AUV modem is a queue | Common link model (STUDY_PLAN §4) |
| D6 | Servers are single-hop edge servers | Servers = AUVs (node→AUV) and the buoy (direct node→buoy). No relay and no cloud edges | A2 has no relays and no cloud tier. Not giving M5 the cloud is faithful to A2; it is noted when comparing |
| D7 | α_i per user (MSMU stores it per user) | One α for all tasks, default 0.5 | Our tasks have no per-user weight. α is a **tuning parameter** (Day 6, validation seeds) |
| D8 | Number of random draws not stated | `n_init` = 10 default | Tuning parameter with the same budget as other methods (Day 6) |
| D9 | No deadline in the objective (τ only in the edge features ρ, ψ) | Same: deadline not in the cost | Faithful. The simulator still drops late tasks |

## Missing parameters
| Parameter | Value used | Status |
|---|---|---|
| α (delay weight) | 0.5 | `[ASSUMPTION]`, tune on validation seeds 0–9 |
| Form of the share randomness | w = V_i·u, u ~ U(0,1), A = w/Σw per server | `[ASSUMPTION]` – A2 §V-A says only "additional randomness" |
| n_init | 10 | `[ASSUMPTION]`, tune |
| P_e, P_t | from the common model: κ f² C (servers), EVO tier power (uplink) | PARAMETERS B.1, B.3 |
| Units in the cost | seconds and joules added with weight α (as A2) | as A2; the relative scale depends on α |

## Hand test (3-node scenario, `test_methods_m5_m6.py`)
Single task from node 0 (A = 1): local / AUV / buoy-direct cost 19.31 / 34.32 / 73.74 at α = 0.5 → **local**; 30.53 / 19.97 / 27.10 at α = 0.9 → **AUV**; delays 33.33 / 16.38 / 15.44 at α = 1 → **buoy-direct**; α = 0 → **local**. All decisions and edge costs match the hand values (to 1e-5).
Three tasks: MCMF = brute force on every draw. The heuristic's best draw vs exhaustive search with the same FCFS objective: gap 0.00 % (α 0.5), **3.42 %** (α 0.9), 0.00 % (α 1.0). The α = 0.9 gap is a property of the heuristic (A2 calls it suboptimal), not a bug.

## Home-setting check (D6.1, 3 Dec) – partial
A2 reports HEU's Exceed_ratio (heuristic cost / optimum) as **1.13–1.22** on its optimal test sets, **1.22 on gt3s6u** (3 servers, 6 users) [VERIFIED: A2, Table I, p.10275 – image read from `NOTES/figure_readings/A2_p10275_tableI.png`]. A2's instance generator is not in the paper ("details are in the open source") and the GDSG dataset (DOI 10.21227/386p-7h83) is behind IEEE DataPort, so A2's own instances cannot be rebuilt here. Check at A2's scale in our cost model (`CODE/experiments/home_checks_m5_m6.py`, `RESULTS/home_checks/m5_m6_m5.txt`): 3 AUVs + buoy, 6 tasks, 100 random instances, heuristic vs exhaustive optimum (5⁶ combinations), n_init 10:

| α | mean ratio | median | max | optimal in |
|---|---|---|---|---|
| 0.5 | 1.0000 | 1.0000 | 1.0000 | 100 % (local dominates at this weight – an easy case) |
| 0.9 (tuned) | **1.046** | 1.037 | **1.209** | 9 % |
| A2 Table I | 1.13–1.22 | – | – | – |

Same order of sub-optimality in the worst case (1.21 vs A2's 1.22 on gt3s6u), but our mean (1.046) is well below A2's 1.13–1.22, so our random instances are easier than A2's test sets (D6.4 review #11); the check supports "no worse than A2 reports", not "matches A2". The cost models differ, so this is a consistency check, not a reproduction.

## Does executing FCFS instead of A2's CPU shares hurt M5? (D6.4 review #6, 3 Dec)
No. On validation seeds the offloaded tasks spend 13.4–15.7 s on the acoustic upload against 1.23–1.45 s of server compute (M2–M6), so the AUV modem, not the CPU, is the bottleneck [CALC: D6.4 review probe, not re-run here]. Setting every share to A = 1 in M5's costing *lowers* its success from 96.65 % to 90.23 %: the random shares act as a congestion signal that spreads tasks over servers [CALC: same probe]. So the share is kept as A2 uses it (to cost the edges), and the paper states that the shares are not executed.

