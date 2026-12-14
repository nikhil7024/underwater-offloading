# Multi-tier underwater computation offloading: simulator, experiments and results

This repository holds the code, configurations, random seeds and raw result files for the paper's experiments S1–S6. You can re-run every table, figure and statistical test in the paper from it.

## Layout
| Path | Contents |
|---|---|
| `PARAMETERS.md` | Every simulation parameter and formula with its value, unit and source |
| `CODE/sim/` | Discrete-event simulator (`engine.py`), scenario builder, default configuration (`config.py`) |
| `CODE/models/` | Acoustic link (Thorp absorption, noise, rate cap), energy, satellite and S6 link-impairment models |
| `CODE/methods/` | M1–M7 and M3-all; `FIDELITY_M*.md` say how each published method was reproduced and what was simplified |
| `CODE/experiments/` | `run_S1.py` … `run_S6.py`, `stats_S*.py`, M7 training, tuning, paper figures and tables; `*.json` are the scenario configurations |
| `CODE/tests/` | Unit and validation checks (`*_output.txt` = their saved output) |
| `RESULTS/S1` … `RESULTS/S6`, `RESULTS/S6_checks` | One folder per run (`<method>/seed<k>/config.json, summary.json, tasks.csv`), plus each experiment's `run_manifest.json` (code hash, seeds, parameters, machine) and its statistics CSVs |
| `RESULTS/M7_training/` | Trained M7 (DDPG) actors (`actor.npz`), training curves and checkpoints |
| `RESULTS/tuning/` | Tuning runs and the chosen method parameters (`chosen.json`, `m7_seeds.txt`) |
| `RESULTS/baseline_wins_thresholded.csv` | Every reference-vs-published comparison, with the verdict under the minimum-effect rule |

## Requirements
Python ≥ 3.10 (results were produced with Python 3.13). Install with `pip install -r requirements.txt`. PyTorch is needed only to retrain M7; evaluation uses the saved `actor.npz` files.

## Dataset (not included)
The task-size distribution comes from the MSMU-UAV-CO dataset: S. Ahamed and A. K. Dewangan, "Time-Indexed 100-UAV Swarm Dataset for Multi-Server Multi-User Mobile Edge Computing", IEEE DataPort, 14 July 2026, doi:10.21227/gzx7-k572 (data CC BY 4.0). The simulator reads only the base table `subtask_table.csv`. IEEE DataPort states that no version 1.0 data file changed in version 2 (October 2026), so any current download gives the same table; its SHA-256 is listed in the dataset's `SHA256SUMS`. A full copy of the dataset is also on Harvard Dataverse, doi:10.7910/DVN/7MXFCH. Download it and put its data tables at

```
DATA/raw/MSMU-UAV-CO/data/subtask_table.csv   (and the other tables)
```

relative to the repository root, as set in `CODE/sim/config.py`.

## Reproducing the paper
Run every command from the repository root.

```
python CODE/experiments/run_S1.py   && python CODE/experiments/stats_S1.py   # default point (Table: S1)
python CODE/experiments/run_S2.py   && python CODE/experiments/stats_S2.py   # load sweep
python CODE/experiments/run_S3.py   && python CODE/experiments/stats_S3.py   # scale
python CODE/experiments/run_S4.py   && python CODE/experiments/stats_S4.py   # bandwidth
python CODE/experiments/run_S5.py   && python CODE/experiments/stats_S5.py   # no hover/hotel term
python CODE/experiments/run_S6.py   && python CODE/experiments/stats_S6.py   # link realism
python CODE/experiments/run_S6_checks.py && python CODE/experiments/stats_S6_checks.py  # retry limit, processing gain
python CODE/experiments/baseline_wins.py        # minimum-effect verdicts
python CODE/experiments/make_paper_tables.py    # LaTeX tables
python CODE/experiments/make_paper_figures.py   # figures (S2, S4)
python CODE/experiments/make_figure_S6.py       # figure (S6)
```

The table and figure scripts write to `PAPER/tables/` and `PAPER/figures/`. To retrain M7: `train_M7_S2.py`, `train_M7_S3.py`, `train_M7_S4.py` (resumable). Method parameters were tuned on seeds 0–9 (`tune.py`). All reported results use the evaluation seeds 1000–1019, and M7 training uses scenario seeds from 100000 upward.

Every simulation parameter, its unit and its source is listed in Table I of the paper; the values used are in `CODE/sim/config.py` and `CODE/experiments/*.json`. Each run's own `config.json` records the exact values it used.


## Files written before the renaming
Scripts and result folders were renamed before release. A few files written by long runs (training and full experiment runs) were not regenerated, so the text inside them still uses the old names: the `run_manifest.json` files of S2–S5 and `RESULTS/S6_checks/`, `RESULTS/tuning_M7.log`, `RESULTS/tuning/summary.txt`, `RESULTS/S5/table_S5.txt` and `RESULTS/source_setting_checks/m7_fig7_breakeven.txt`. Their numbers are unchanged. Old name → current name:

| Old | Current |
|---|---|
| `methods/a14_rule.py`, `ddpg_a8.py`, `train_ddpg_a8.py`, `a2_mcmf.py` | `methods/tier_rule.py`, `ddpg.py`, `train_ddpg.py`, `mcmf_variant.py` |
| `experiments/run_S6_review2.py`, `stats_S6_review2.py`, `RESULTS/S6_review2/` | `run_S6_checks.py`, `stats_S6_checks.py`, `RESULTS/S6_checks/` |
| `experiments/home_checks_m5_m6.py`, `home_check_m7_fig7.py`, `a8_home*.json`, `RESULTS/home_checks/`, `RESULTS/M7_home*/` | `source_setting_checks_m5_m6.py`, `source_setting_check_m7.py`, `m7_source_setting*.json`, `RESULTS/source_setting_checks/`, `RESULTS/M7_source_setting*/` |
| `experiments/probe_d64.py`, `probe_review1_m7.py` | `probe_m7_bound_and_cloud_use.py`, `probe_m7_deadline_term.py` |
| `tests/day1_parameter_checks.py`, `link_day2_checks.py`, `phase0_dataset_facts.py` | `tests/parameter_checks.py`, `link_checks.py`, `dataset_facts.py` |
| `RESULTS/tune_v2.log`, `tune_v3_M7.log` | `RESULTS/tuning_methods.log`, `tuning_M7.log` |

## Licence
Code and result files: MIT (see `LICENSE`). The MSMU-UAV-CO dataset keeps its own licence.
