# FIDELITY_M4 – A14 tier rule
**Code:** `CODE/methods/a14_rule.py` → `A14TierRule(eta)`, `a14_target` · **Written:** 2026-12-03 · **Tests:** `CODE/tests/test_methods.py::test_m4_*` (pass)
**Source:** [A14] Chen, Cai, Zhang, "AUV-aided computing offloading for multi-tier underwater computing: A Stackelberg game learning approach", Ocean Engineering 297:117109, 2024, DOI 10.1016/j.oceaneng.2024.117109. Full text in `LITERATURE/AUV-Aided_Computing_Offloading_for_Multi-Tier_Underwater_Computing_A_Stackelberg_Game_Learning_Approach.pdf`, re-read 3 Dec.

## What was taken from the paper
| Item | A14 | Where | Our code |
|---|---|---|---|
| Distances | γ1 = min_j ‖P_CH_i − P_AUV_j‖₂, γ2 = min_k ‖P_CH_i − P_Buoy_k‖₂ | §3, p.3 | 3-D distances from the scenario |
| Rule | γ1 ≤ γ2 → AUV j; γ1 > γ2 and a_i < η → buoy k; a_i ≥ η → LEO via the nearest buoy | §3, p.3 | `a14_target` |
| One target per task | Σ indicators = 1 | §3, p.3 | one Assignment per task |
| Complexity a_i | cycles per bit: T_com = l_i·a_i / τ | Eq. (10), p.4 | a_i = task cycles / bits = c_b |
| CH → buoy link | direct acoustic link (rate R_{i,k}) | Eq. (13), p.4 | `Assignment(..., via="direct")` (added to the simulator on 3 Dec for this method) |
| Buoy → LEO | buoy relays to the satellite | Eq. (26), §3 | sat stage then cloud CPU |
| Result return | ignored | §3, p.3 | ignored (simulator) |

## Deviations and why
| # | A14 | Here | Why |
|---|---|---|---|
| D1 | The rule picks only the target; the **offloaded data size l_i ≤ L_i** and the **unit prices** come from the Stackelberg game solved by GSA_IDE (Eqs. 27–48, Alg. 1) | Full offload (split = 1); no pricing | The game needs ω, the price bounds, ξ1–ξ3 and τ, which A14 does not report (REVIEW_MATRIX A14; Table 2). So the native variable l_i cannot be reproduced faithfully. M4 is "A14's tier rule", as STUDY_PLAN §3 defines it – not GSA_IDE |
| D2 | η not reported | `eta` is a required argument | `UNKNOWN – needs source`. Because every task has the same a_i = c_b, η only switches all "far-from-AUV" tasks between buoy (η > c_b) and LEO (η ≤ c_b). To be fixed on Day 6 by tuning on validation seeds with the same budget as other methods |
| D3 | Ambiguous case γ1 ≤ γ2 and a_i ≥ η (text sets both the AUV and the LEO indicator) | AUV | `[INFERENCE]`: the AUV clause comes first and Σ indicators = 1 forbids two targets |
| D4 | 6 AUVs, 9 buoys, 8 CHs, 3 × 3 km (Table 2) | Our scenario: 5 AUVs, **1 buoy**, 20 nodes, 3.96 × 3.96 km (PARAMETERS B.6) | Common setting for all methods (STUDY_PLAN §4). With one buoy the rule sends few tasks to the buoy tier: 2 of 20 nodes in seed 0 |
| D5 | Links: CH→AUV at 204 kHz, 1 kHz bandwidth; CH→buoy 25 kHz, 1 kHz; CH power 0.4 W; noise = 2 Wenz terms | Common acoustic model: 26 kHz, 16 kHz, EVO power tiers, 4-term noise, rate capped at 13.9 kbit/s | Common link model for all methods (STUDY_PLAN §4; PARAMETERS C-1, C-2) |
| D6 | AUVs move with a vortex current but stay still while receiving | AUVs hover at fixed points | STUDY_PLAN D4 (fixed AUV positions) |
| D7 | Buoy modem is a receiver for both CH uploads and relays | Direct uploads queue at the buoy modem; AUV relays hold only the AUV modem | Engine limit: one resource per stage `[ASSUMPTION: optimistic for mixed use]` (engine docstring). M4 itself never relays, so it is not affected; M3 can mix both |
| D8 | Single time slot, game solved once; no deadlines | Per-slot decisions, 120 s deadline, drop at deadline | Common evaluation protocol |
| D9 | A14 metric = utility; no delay/energy | Deadline success, energy | Common metrics |

## Tuning (D6.2, 3 Dec, validation seeds 0–9)
η ∈ {5·10³, 10⁴, 2·10⁴, 5.8·10⁴, 10⁵}: every η > c_b = 10⁴ gives identical runs (40.17 % success, 28 503 J); η ≤ 10⁴ sends far nodes to the cloud (40.02 %, 33 805 J – cloud compute energy). **Chosen: η = 5.8·10⁴**, the buoy-vs-cloud break-even c_b* = (1/R_sat + t_sat/Z)/(1/f_buoy − 1/f_cloud) ≈ 5.8·10⁴ cycles/bit for Z ≈ 2·10⁵ bit `[INFERENCE: our proposal; A14 gives no value]` (identical to the other η > 10⁴). Home-setting check: not possible (A14 reports only game utilities, and ω, prices, ξ and τ are unreported).

## Re-tuning with per-task c_b (progress review #4, 3 Dec, validation seeds 0–9)
With one c_b for every task, η could not separate tasks (all η > 10⁴ gave identical runs). c_b is now drawn per task, U[7324, 14648], and η was re-tuned on {8056, 9521, 10986, 12451} (10/30/50/70 % points of that range) + 5.8·10⁴ (break-even) [CALC: RESULTS/tuning/summary.txt]:

| η | success % | energy kJ |
|---|---|---|
| 8056 | 39.89 | 33.98 |
| 9521 | 39.89 | 33.10 |
| 10986 | 39.94 | 31.93 |
| 12451 | 39.99 | 30.81 |
| **5.8·10⁴ (chosen)** | **39.99** | **28.51** |

η now matters, but only for energy (more tasks to the cloud at low η, ≈ 500 J of cloud compute each): success moves by 0.1 point. M4's success is set by its first clause – every node with an AUV nearer than the buoy offloads its whole task to that AUV – which is why M4 stays close to M2 (34.2 %). Stated in the paper as a property of A14's rule in this scenario. **One buoy vs A14's nine (D6.4 review #4):** A14 has 9 buoys for 8 CHs in 3 × 3 km (Table 2, p.8), so its buoy clause (γ1 > γ2) fires often; our scenario has one buoy at the area centre, so most nodes have an AUV nearer than the buoy and M4 behaves close to nearest-AUV (M2). This is a property of the common scenario, stated next to M4's results; no buoys are added, because the other methods would gain them too and S1–S5 do not vary the buoy count.

## Missing parameters (ASSUMPTION / UNKNOWN in PARAMETERS.md)
| Parameter | Used value | Status |
|---|---|---|
| η | required argument (tests: 1·10⁴ and 2·10⁴) | UNKNOWN in A14 → tuned on Day 6 |
| Buoy CPU τ_Buoy | 5.2·10⁹ cycles/s | `[ASSUMPTION]` B.5 (A14 does not report it) |
| AUV CPU τ_AUV | 1.5·10⁹ cycles/s | `[VERIFIED: A8]`; A14 does not report it |
| LEO/cloud CPU | 50·10⁹ cycles/s | `[VERIFIED: ZHAO]`; A14 does not report it |
| Buoy depth/position | surface, area centre | `[ASSUMPTION]` B.6 |
| Satellite link | 0.1 Mbit/s, 2 × 4.57 ms | `[VERIFIED: ROSTE]`; 2 legs `[ASSUMPTION]` (as A10) |

## Native-variable check (STUDY_PLAN §3, review #4)
A14's native decision variables: target (fixed rule – kept), l_i (game – not reproducible, D1), prices (leader – not applicable without a payment model). Kept: target. Listed as a deviation: l_i.

## Home-setting check (STUDY_PLAN §3, Day 6)
**Not possible as specified:** A14 reports only utility values (Figs. 3, 6; Tables 3–4), which depend on ω, prices and ξ that are not reported, and no delay or energy figure. The only part we can check against the paper is the rule itself (done: decision table below and `test_m4_rule_table`). To be stated in the paper.

## Hand check
Scenario B (buoy at (1980, 0, 0)): node 0 γ1 990.05 ≤ γ2 1988.16 → AUV; node 1 990.05 > 180.00 → buoy if a = 10⁴ < η, LEO otherwise; node 2 500.10 ≤ 1123.59 → AUV.
| Task | η | Hand route | Hand finish (s) | Simulator |
|---|---|---|---|---|
| 0 | 2·10⁴ | AUV | TX + 0.6600 + 1.3333 = 16.381856 | same |
| 1 | 2·10⁴ | buoy, direct | TX + 180/1500 + 0.3846 = 14.893105 | same |
| 2 | 2·10⁴ | AUV (queued behind task 0) | 2TX + 0.3334 + 1.3333 = 30.443712 | same |
| 1 | 1·10⁴ (= a, so a ≥ η) | LEO via buoy | TX + 0.12 + 2 + 0.00913 + 0.04 = 16.557622 | same |
Rule boundaries (γ1 = γ2 → AUV; a = η → LEO; float round-off of 10⁴·Z/Z → treated as equal) tested in `test_m4_rule_table`.

## Fix made during testing
`a_i = cycles/bits` gave 9 999.999… instead of 10⁴ for some tasks, so with η = 10⁴ a few tasks went to the buoy. Values within 10⁻⁹ (relative) of η now count as equal.


## Status in the paper (4 Dec 2026, review_1 #2)
Without A14's Stackelberg game (in which each cluster head chooses how much to offload) and with one buoy instead of nine, M4 behaves much like M2 (S1: 38.6 % vs 32.8 % success). It is therefore reported as **a reduced variant of A14, not the published method**: it is left out of the reference-vs-published comparison (`stats_S#.py`: `PUBLISHED = ("M5", "M6", "M7")`) and of the paper's "where simple baselines win" list. A tuned offload fraction was the alternative fix; not done (time).
