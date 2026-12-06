# FIDELITY_M7 – DDPG partial offloading (A8)
**Code:** `CODE/methods/ddpg_a8.py` (state, action, reward, NumPy actor `A8DDPG` for evaluation – no PyTorch needed) · `CODE/methods/train_ddpg_a8.py` (PyTorch training, resumable) · **Written:** 2026-12-03 · **Tests:** `CODE/tests/test_m7.py` 4/4 (`test_m7_output.txt`)
**Trained files:** `RESULTS/M7_training/main/` (actor.npz, training_curve.csv, meta.json, checkpoint.pt), `RESULTS/M7_training/hand_w0.0/`, `hand_w0.7/`
**Source:** [A8] J. C. Cepeda-Pacheco, M. C. Domingo, "Reinforcement Learning and Multi-Access Edge Computing for 6G-Based Underwater Wireless Networks", IEEE Access 13:60627–, 2025. `LITERATURE/Reinforcement_Learning_and_Multi-Access_Edge_Computing_for_6G-Based_Underwater_Wireless_Networks.pdf`. Table 2 is an image: read from `NOTES/figure_readings/A8_p60638_table2.png` (rendered 3 Dec).

## What was taken from the paper
| Item | A8 | Where | Our code |
|---|---|---|---|
| State | s(t) = [AUV coordinates, task sizes L_kj] | §IV-C (1), p.60637 | `state_vector`: bits per node / 3e5 + AUV x, y, depth (normalised) |
| Action (offloading part) | α_kj ∈ [0,1], fraction offloaded to the MEC AUV | §IV-C (2), p.60637 | `assignments_from_action`: α_n per node → `Assignment("auv", auv=nearest, split=α_n)`; α = 0 → local |
| Reward | z(t) = −Σ[(1−ω)·D + ω·E], ω = 0.7 | §IV-C (3), p.60637; Table 2 p.60638 | `slot_reward` |
| Networks | actor and critic: 2 hidden layers, 400 and 300 neurons | §V-B, p.60638 | `Actor`, `Critic` (ReLU; sigmoid output for α) |
| Hyper-parameters | τ 0.001, γ 0.9, Adam, lr 0.001 (actor) / 0.002 (critic), noise σ 0.05, batch 64 | §V-B p.60638; batch: Fig. 5 | `HP` in `train_ddpg_a8.py` |
| Training length | 2000 episodes; converges ≈ 250 episodes | §V-B, Fig. 4–5 | 2000 episodes run |
| Algorithm | DDPG with replay memory, target networks, soft update | Alg. 3, §IV-B | `Trainer.learn` |

## Deviations and why
| # | A8 | Here | Why |
|---|---|---|---|
| D1 | Action also contains the AUV velocities (v_mec, v_local) | Removed | AUVs hover at fixed points (STUDY_PLAN D4) |
| D2 | Action also contains the MEC CPU shares f^m_kj | Removed | Engine has FCFS servers, no processor sharing (same limit as M5; native-variable rule: listed) |
| D3 | One MEC AUV serves 4 local AUVs; a CH's task is split between its local AUV and the MEC AUV | Node splits between its own MCU and its nearest AUV | Our tiers: nodes compute locally, AUVs are the edge (STUDY_PLAN §4). Buoy and cloud are not used by M7 (A8 sends only non-critical data to the cloud) |
| D4 | D and E from A8's analytic model, no queues | D̂, Ê from our route preview with an FCFS backlog estimate | Same role (model values); adds queueing, which our simulator has |
| D5 | One task per CH per slot, 60 slots per episode | Poisson tasks (λ 1.0 per node per slot, slots 0–9), 20 slots per episode; all tasks of a node in a slot share α_n | Common scenario (PARAMETERS B.4, B.6) |
| D6 | Area 100 × 100 m, B 2 kHz, P_T 1 mW, 1200 cycles/bit, k 1 (Table 2) | Common model: 3.96 × 3.96 km, 16 kHz, EVO power tiers, c_b 1e4, k 1.5 | Common setting (PARAMETERS C-1, C-2, C-7) |
| D7 | Training episodes: A8's random scenario per episode is not described | Fresh scenario per episode from TRAINING seeds 100000+ (never validation 0–9 or evaluation 1000+) | Keep test seeds unseen |
| D8 | "Exploration noise variance σ = 0.05" | Gaussian noise with standard deviation 0.05, clipped to [0, 1] | `[INFERENCE]`: σ is normally a standard deviation; the paper's word "variance" makes it ambiguous |
| D9 | Deadline not in the reward | Same (deadline not in the reward); the simulator drops late tasks | Faithful |
| D10 (3 Dec, progress review #4) | State = AUV coordinates + task sizes L; A8's C is one fixed value, so L fixes each task's workload | State also carries the CPU cycles arriving per node (`state_vector(..., with_cycles=True)`; input 2N + 3A) whenever c_b is drawn per task | With per-task c_b the size alone no longer tells the workload; without this M7 would be the only method that cannot see it `[INFERENCE: natural extension of A8's state]`. Old actors (hand, home check, `main`) keep the A8 layout; `A8DDPG` picks the layout from the actor's input size |
| D11 (3 Dec, progress review #1) | ω = 0.7 (Table 2) | ω tuned on {0.1, 0.3, 0.5, 0.7, 0.9} like M5's α (α ≡ 1 − ω) – §"ω tuning" below | Equal tuning: the delay/energy weight is tuned for every method that has one |
| D12 (3 Dec, D6.4 review #1) | State has no queue information (A8's model has no queues) | Optional backlog inputs: queued work [s]/120 s at each node's CPU and at each AUV's modem and CPU (`state_vector(..., with_backlog=True)`, `train_ddpg_a8.py --backlog`; 3N + 5A inputs) | M3, M5 (D3) and M6 all see the backlog; M7 was the only adaptive method that did not `[INFERENCE: extension]`. Tested, **not kept**: on 3 training seeds at ω 0.3 the backlog layout reaches 65.27 % vs 69.24 % without it (`RESULTS/tuning/m7_seeds.txt`); M7 in S1–S5 uses the A8 layout + cycles (D10) |

## Missing parameters
| Parameter | Value | Status |
|---|---|---|
| Replay memory size | 100 000 transitions | `[ASSUMPTION]` – not given in A8 |
| Weight initialisation, output activation | PyTorch defaults; sigmoid for α ∈ [0,1] | `[ASSUMPTION]` – not given |
| Convergence test | mean reward of the last 100 episodes within 1 % of the 100 before (from episode 200) | `[ASSUMPTION]` – A8 judges convergence from the curve |
| Stop budget | 2 h cumulative training time (decided by the authors, 3 Dec) | used: 1298 s, not reached |
| ω | 0.7 | `[VERIFIED: A8, Table 2, p.60638]`; a tuning candidate on Day 6 like α of M5 |

## Hand test (single task at node 0, 3-node hand geometry; `test_m7.py`)
| Check | Hand | Code |
|---|---|---|
| Reward ω 0.7 at α = 0 / 0.5 / 1 | −13.696 / −25.135 / −41.489 | same |
| Reward ω 0 at α* = 0.66604 | −11.132 (branches finish together) | −11.132 |
| Learned α, ω = 0 (400 episodes) | 0.666 | **0.669** |
| Learned α, ω = 0.7 (400 episodes) | 0 (energy slope +22.9 > 0) | **0.000** |
| NumPy actor = PyTorch actor | – | max diff 1.2·10⁻⁷ |

## Training on the default scenario (`RESULTS/M7_training/main/`) – single c_b 10⁴, superseded 3 Dec by the ω-tuned actors below
2000 episodes in 1298 s of training (2 CPU cores) – the 2 h budget was not needed. Training curve, 200-episode blocks:

| Episodes | Mean reward | SD | Training success | Mean α |
|---|---|---|---|---|
| 0–199 | −11 283 | 3257 | 56.7 % | 0.253 |
| 200–399 | −8 920 | 1298 | 65.5 % | 0.143 |
| 400–999 | −8 581 to −8 849 | ≈1100–1280 | 68.3–69.3 % | 0.16–0.18 |
| 1000–1999 | −8 674 to −8 830 | ≈1150–1250 | 67.3–69.4 % | 0.15–0.17 |

**Converged:** plateau from about episode 200–400 (our 1 % rule fired at episode 217); A8 reports ≈ 250. No improvement after episode ~600.
Sanity run on validation seeds 0–9 (not results): success M7 66.9 % vs M1 54.3 %, M2 34.5 %; actor mean α 0.17, 65 % of tasks with α < 0.05 (almost local) – consistent with ω = 0.7 weighting energy, where offloading costs ~10× the node's local energy.

## Home-setting check (D6.1, 3 Dec) – partial
Setting: `CODE/experiments/a8_home.json` (A8's 100 m cell: 4 nodes, 1 AUV, 20 kHz / 2 kHz link, no deadline), ω 0.7, 800 episodes per run, one training seed (0). Outputs `RESULTS/M7_home/batch{64,512}/`, `RESULTS/M7_home/summary.txt` [CALC: training_curve.csv]:

| batch | mean reward ep. 0–99 | ep. 100–199 | last 100 | s.d. last 100 | 1 % rule fired at |
|---|---|---|---|---|---|
| 64 | −550.3 | −540.8 | **−525.8** | 45.6 | ep. 200 |
| 512 | −696.8 | −541.2 | **−547.9** | 46.3 | ep. 207 |

A8 Fig. 5: batch 64 converges and 512 does not. **Ours: batch 64 ends with the higher reward (+22, ≈ 4 %) and starts faster, but batch 512 also plateaus** (the 1 % rule fires at about the same episode). Direction matches; "512 does not converge" is **not reproduced**. The gap (22) is under half of one run's per-episode s.d. (≈ 46), and there is only one training seed, so this is not a significant difference `[INFERENCE]`. Every episode reaches 100 % success here (no deadline in A8's setting), so reward differences come from energy and delay only.

## ω tuning (D6.2 re-run, 3 Dec, progress review #1; validation seeds 0–9, per-task c_b)
One actor per ω, A8's DDPG settings, 2000 episodes each on training seeds 100000+, state with cycles (D10). Trained in the cloud workspace (PyTorch 2.15.0, CPU), two runs at a time, 1199–1270 s each; every run met the 1 % convergence rule (episode 200–334). Evaluated by `CODE/experiments/tune.py` [CALC: RESULTS/tuning/summary.txt]:

| ω | 0.1 | **0.3 (chosen)** | 0.5 | 0.7 (A8) | 0.9 |
|---|---|---|---|---|---|
| success % | 68.14 | **69.86** | 67.92 | 64.88 | 55.40 |
| energy kJ | 26.75 | 26.71 | 26.55 | 25.62 | 24.13 |

At matched weights M7 is close to M5 (ω 0.7 = 64.88 % vs M5 α 0.3 = 69.67 %); M5 at its best (α 0.9) reaches 96.65 %. Tuning ω closes only 5 points of that gap, so the rest comes from M7's action space: A8 splits each task between the node and its nearest AUV (D3), with no route to the buoy, the cloud or another AUV, which M5, M6 and M3 all use. One training seed per ω: the 0.1 vs 0.3 order is within noise `[INFERENCE]`. Actors: `RESULTS/M7_training/omega_<ω>/` (checkpoints only in the cloud workspace).

## Home-setting check 2 (D6.1, 3 Dec): A8 Fig. 7 – cost vs data size
**A8 reports** (Fig. 7, p.60640; bars read from the page image `NOTES/figure_readings/A8_p60640_fig7.png` `[INFERENCE: figure reading]`): total weighted cost (delay + energy) for L = 10⁴ / 10⁵ / 10⁶ bytes – DDPG ≈20 / ≈175 / ≈1770, Locally ≈25 / ≈265 / ≈2265, Offloading ≈35 / ≈450 / ≈3000 (AC not rebuilt). So: cost grows with L; DDPG is lowest at every size (22–34 % below Locally at 10⁵–10⁶ bytes); full offloading is highest (1.3–1.7× Locally) [VERIFIED: A8, Fig. 7 and text, p.60640].
**Our setting:** `CODE/experiments/a8_home_L{10000,100000,1000000}B.json` = a8_home.json (A8 Table 2) with every task of L bytes and 20 000 s slots, so no queue carries over between slots (A8's delay model has none). M7 retrained per size (800 episodes, ω 0.7, A8's DDPG settings). Cost = 0.3·Σdelay + 0.7·dynamic energy, seeds 0–9. Script `CODE/experiments/home_check_m7_fig7.py` → `RESULTS/home_checks/m7_fig7.txt` [CALC].

| L [byte] | DDPG | Locally | Offloading | DDPG / Locally | Offloading / Locally | A8 DDPG / Locally |
|---|---|---|---|---|---|---|
| **A. common accounting** (AUV receive energy on) | | | | | | |
| 10⁴ | 228.7 | 222.0 | 1055.0 | 1.030 | 4.75 | ≈0.8 |
| 10⁵ | 2254.9 | 2219.7 | 10526.1 | 1.016 | 4.74 | ≈0.66 |
| 10⁶ | 22197.0 | 22197.0 | 105236.8 | 1.000 | 4.74 | ≈0.78 |
| **B. A8's accounting** (AUV receive energy off; DDPG retrained) | | | | | | |
| 10⁴ | 200.8 | 222.0 | 657.4 | **0.905** | 2.96 | ≈0.8 |
| 10⁵ | 2076.5 | 2219.7 | 6549.7 | **0.935** | 2.95 | ≈0.66 |
| 10⁶ | 22197.0 | 22197.0 | 65472.3 | 1.000 | 2.95 | ≈0.78 |

**Matches:** full offloading is the worst strategy at every size. *(Not counted as a match – D6.4 review #7:* cost grows ×9.8–10.7 per decade here vs A8's ×6.7–10.1, but in our model delay and energy are linear in L, so this growth follows from the model, not from fidelity.)
**Absolute scale differs (D6.4 review #7):** our costs are 8–35× A8's bars: Locally 8.4–9.8×, DDPG 11.4–12.9× (A) / 10.0–12.5× (B), Offloading 23–35× (A) / 15–22× (B) [CALC from the table above and the A8 readings]. The task count is not the cause (≈241 tasks per run here; A8: 4 CHs × 60 slots = 240). Possible causes, not checked: A8's unreported local-energy coefficient µ, the units of A8's cost (A8 sets sizes "in Kbytes" and cycles "in Megacycles/second", p.60638), and our receive energy and FCFS modem sharing `[INFERENCE]`. Only the orderings and ratios are compared above.
**Does not match in A:** DDPG is not below Locally – it learns to stay almost local (mean α 0.01–0.07). Cause, checked in code (`RESULTS/home_checks/m7_fig7_breakeven.txt`, cause table in m7_fig7.txt): (i) on A8's own link (2 kHz, 1 mW, Shannon) the rate is 27–29 kbit/s, below the f_node/c_b = 50 kbit/s that offloading needs to beat local delay (it would need SNR ≥ 75.3 dB; we have 40.8–43.4 dB), so only a partial split run in parallel can help; (ii) our common model charges the AUV's receive energy (EVO 0.8 W × airtime), which A8's energy (local CPU + transmit + MEC CPU) does not count. With receive energy on, the best fixed split is α = 0 (2282 → no saving); with it off, α = 0.1 cuts the cost 9 % (2282 → 2073).
**In B (A8's accounting)** DDPG learns to split (α ≈ 0.15) and is 6.5–9.5 % below Locally at 10⁴–10⁵ bytes: the direction of A8's result is reproduced, the size is smaller than A8's 22–34 %. **At 10⁶ bytes DDPG outputs α = 0 exactly:** the state's task size (8·10⁶ bit) is 27× our fixed normalisation (BITS_SCALE = 3·10⁵ bit), the actor's sigmoid saturates (overflow warning in `NumpyActor`), so this point is an artefact of our normalisation, not a property of A8's method. Remaining gap in Offloading / Locally (2.95× vs A8 1.3–1.7×): our 4 nodes share the AUV modem first-come-first-served (A8: OFDMA, parallel), and A8's local energy coefficient µ is not reported (Table 2), so our MCU energy model can make local cheaper than A8's `[INFERENCE]`.
**For the study:** this explains why M7 offloads little in our default scenario – with realistic modem receive power, partial offloading rarely pays at A8's link rates; the result is a property of the accounting, which applies to every method alike.

## Queue backlog and training seeds (D6.4 review #1–#3, 3 Dec; validation seeds 0–9, per-task c_b)
- ω grid with backlog inputs (D12), training seed 0: 65.66 / 66.44 / 66.35 / 59.30 / 50.26 % for ω 0.1 / 0.3 / 0.5 / 0.7 / 0.9 – lower than without backlog at every ω (68.14 / 69.86 / 67.92 / 64.88 / 55.40 %). ω 0.3 is chosen in both layouts (0.3 and 0.5 tie at 66.4 % with backlog; lower energy wins).
- 3 training seeds at ω 0.3 (`CODE/experiments/m7_seeds.py`): A8 layout + cycles 69.86 / 67.70 / 70.17 % (mean 69.24 %, sd across training seeds 1.34); + backlog 66.44 / 64.72 / 64.65 % (mean 65.27 %, sd 1.01). Rule fixed before the runs: higher mean wins → **A8 layout + cycles, ω 0.3, mean of 3 training seeds** is M7 in S1–S5. All 7 runs met the 1 % convergence rule (episodes 200–402).
- Action-space bound: M3's greedy rule on M7's routes reaches 89.69 % (`RESULTS/tuning/probe_d64_1.txt`), so about 20 points of M7's gap to M5 come from the learned policy, not from its routes and not from missing queue information. Candidate causes, not tested `[INFERENCE]`: one split per node per slot (A8's action) vs per-task decisions; DDPG converging to a cautious split.



## Reward probe (4 Dec 2026, review_1 #3)
**Question:** M7 is ~20 points below M3 on M7's own routes (89.69 %, which plans with the simulator's exact model) – does a deadline term in the reward close the gap?
**Probe:** `slot_reward(..., deadline_penalty=P)`; each task whose estimated finish is after its deadline costs (1−ω)·P extra, P = 120 s `[ASSUMPTION: one deadline]`. Trained with `train_ddpg_a8.py --omega 0.3 --seed j --deadline-penalty 120` for j = 0, 1, 2 (2000 episodes each, all else as the default M7) → `RESULTS/M7_training/probe_deadline_s{0,1,2}/` (checkpoints not kept on the device).
**Result (`CODE/experiments/probe_review1_m7.py` → `RESULTS/tuning/probe_review1_m7.txt`, validation seeds 0–9, mean of 3 actors):** default reward 69.24 % (sd 1.34) / 4.04 kJ; deadline penalty 67.61 % (sd 1.50) / 4.00 kJ. **No improvement**, so M7 in S1–S5 is unchanged (rule fixed before the run). Not tested: one split per task instead of per node and slot; FCFS service of the shared modem.
