"""Day 7 – statistics for S5 (RQ3; EXPERIMENTS.md §3–§5). Reads RESULTS/S5/ (AUV terms OFF) and RESULTS/S1/ (ON).
1. Decision check: the switches change accounting only, so every task must have the same route and outcome as in S1.
   (a) categorical columns of tasks.csv (target, via, auv, success, fail_reason) must equal S1 exactly, numeric columns
   within 1e-3 (s) – max |diff| reported; (b) M7 only: its actor is a NumPy MLP, and S1 was run with another NumPy
   build (device), so splits can differ in the last digits; M7 with the AUV terms ON is therefore re-run here in THIS
   environment (not saved) and must equal the S5 tasks.csv byte for byte. Any failure stops the script.
2. OFF table: the stats_S1.py procedure applied to RESULTS/S5/ (mean ± 95 % CI over 20 seeds; M7 = mean of 3 actors;
   paired two-sided Wilcoxon vs. the best, Holm; exact unless zeros/ties – variant per row) -> *_S5_off.* files.
3. Dilution table (absolute J): per method, total ON (S1), total OFF (S5), AUV term = ON − OFF, and the components.
   Paired differences between methods are the same ON and OFF whenever the AUV term is the same for every method
   and seed (checked: max spread of the AUV term reported). Percent differences: only against M3 [ASSUMPTION: the
   reference method whose non-AUV energy (8.3 kJ in S1) is of the same order as M2, M4, M5, M7; EXPERIMENTS §3
   forbids % against M1's non-hover energy], given ON and OFF, plus the dilution factor OFF-% / ON-%.
Outputs (RESULTS/S5/): decision_check_S5.txt, table_S5_off.csv, wilcoxon_S5_off.csv, energy_breakdown_S5_off.csv,
per_seed_S5_off.csv, m7_actors_S5_off.csv, baseline_vs_published_S5_off.csv, dilution_S5.csv, table_S5.txt
"""
import csv
import filecmp
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import stats_S1  # noqa: E402

S1 = os.path.join(ROOT, "RESULTS", "S1")
D = os.path.join(ROOT, "RESULTS", "S5")
METHODS = stats_S1.METHODS
SEEDS = stats_S1.SEEDS
REF = "M3"


def run_dirs(base, m):
    if m == "M7":
        return [os.path.join(base, "M7", f"actor_s{j}", f"seed{s}") for j in range(3) for s in SEEDS]
    return [os.path.join(base, m, f"seed{s}") for s in SEEDS]


def energy(base, m):
    """per-seed total and components (J); M7 = mean over its 3 actors."""
    rows = []
    for s in SEEDS:
        ps = ([os.path.join(base, "M7", f"actor_s{j}", f"seed{s}") for j in range(3)] if m == "M7"
              else [os.path.join(base, m, f"seed{s}")])
        sm = [json.load(open(os.path.join(p, "summary.json"))) for p in ps]
        comps = sorted(set().union(*[x["energy_j"] for x in sm]))
        rows.append({c: float(np.mean([x["energy_j"].get(c, 0.0) for x in sm])) for c in comps}
                    | {"total": float(np.mean([x["total_energy_j"] for x in sm]))})
    return rows


def main():
    L = [__doc__]
    # 1. decision check
    import pandas as pd
    cat = ["target", "via", "auv", "success", "fail_reason"]
    n, bad, maxd = 0, [], {}
    for m in METHODS:
        for a, b in zip(run_dirs(S1, m), run_dirs(D, m)):
            n += 1
            x, y = pd.read_csv(os.path.join(a, "tasks.csv")), pd.read_csv(os.path.join(b, "tasks.csv"))
            ok = x.shape == y.shape and all(x[c].fillna("").astype(str).equals(y[c].fillna("").astype(str)) for c in cat)
            for c in x.columns:
                if c not in cat and x[c].dtype.kind == "f" and x[c].notna().any():
                    d = float(np.nanmax(np.abs(x[c].to_numpy() - y[c].to_numpy())))
                    maxd[c] = max(maxd.get(c, 0.0), d)
                    ok &= d <= 1e-3
            if not ok:
                bad.append(os.path.relpath(b, ROOT))
    msg = [f"Decision check (a): {n} runs, S5 vs S1 tasks.csv: {len(bad)} differ beyond tolerance"
           + (": " + ", ".join(bad[:10]) if bad else ""),
           "  max |diff| per numeric column: " + ", ".join(f"{c} {v:.3g}" for c, v in maxd.items() if v)
           + (" (all others 0)" if maxd else "")]
    import sim
    from methods.ddpg_a8 import A8DDPG
    from run_S1 import M7_ACTORS
    cfg_on = sim.load_config(os.path.join(HERE, "default_M.json"))
    tmp = os.path.join(D, "_m7_on_check")
    nb = 0
    for s in SEEDS:
        sc = sim.generate(cfg_on, s)
        for j, p in enumerate(M7_ACTORS):
            sim.run(cfg_on, sc, A8DDPG(p, omega=0.3)).save(tmp)
            nb += not filecmp.cmp(os.path.join(tmp, "tasks.csv"),
                                  os.path.join(D, "M7", f"actor_s{j}", f"seed{s}", "tasks.csv"), shallow=False)
    for fn in os.listdir(tmp):
        os.remove(os.path.join(tmp, fn))
    os.rmdir(tmp)
    msg.append(f"Decision check (b): M7 re-run ON in this environment vs S5 (OFF): {nb} of {3 * len(SEEDS)} tasks.csv differ")
    msg = "\n".join(msg)
    open(os.path.join(D, "decision_check_S5.txt"), "w").write(msg + "\n")
    L.append(msg)
    if bad or nb:
        print("\n".join(L))
        raise SystemExit("decisions differ between ON and OFF – stop")
    # 2. OFF table with the S1 procedure, written under *_S5_off names
    stats_S1.D = D
    stats_S1.main()
    for fn in ("table", "wilcoxon", "energy_breakdown", "per_seed", "m7_actors", "baseline_vs_published"):
        os.replace(os.path.join(D, f"{fn}_S1.csv"), os.path.join(D, f"{fn}_S5_off.csv"))
    off_txt = open(os.path.join(D, "table_S1.txt"), encoding="utf-8").read()
    os.remove(os.path.join(D, "table_S1.txt"))
    L.append("\n================ AUV propulsion/hover/hotel OFF (stats_S1.py procedure on RESULTS/S5) ================")
    L.append(off_txt.split('"""', 2)[-1] if off_txt.startswith('"""') else off_txt[off_txt.find("n = "):])
    # 3. dilution
    on = {m: energy(S1, m) for m in METHODS}
    off = {m: energy(D, m) for m in METHODS}
    auv = {m: np.array([a["total"] - b["total"] for a, b in zip(on[m], off[m])]) for m in METHODS}
    allauv = np.concatenate(list(auv.values()))
    L.append(f"\nAUV term ON − OFF per run: min {allauv.min():.6f} J, max {allauv.max():.6f} J "
             f"(spread {allauv.max() - allauv.min():.3g} J over all methods and seeds)")
    tot_on = {m: np.array([r["total"] for r in on[m]]) for m in METHODS}
    tot_off = {m: np.array([r["total"] for r in off[m]]) for m in METHODS}
    comps = sorted(set().union(*[r.keys() for m in METHODS for r in on[m]]) - {"total"})
    rows = []
    for m in METHODS:
        row = dict(method=m, total_on_J=round(tot_on[m].mean(), 1), total_off_J=round(tot_off[m].mean(), 1),
                   auv_term_J=round(auv[m].mean(), 1))
        row |= {f"{c}_on_J": round(float(np.mean([r.get(c, 0.0) for r in on[m]])), 1) for c in comps}
        row |= {f"{c}_off_J": round(float(np.mean([r.get(c, 0.0) for r in off[m]])), 1) for c in comps}
        if m != REF:
            d_on = tot_on[m] - tot_on[REF]
            d_off = tot_off[m] - tot_off[REF]
            pct_on = 100 * d_on.mean() / tot_on[REF].mean()
            pct_off = 100 * d_off.mean() / tot_off[REF].mean()
            row |= dict(diff_vs_M3_on_J=round(d_on.mean(), 1), diff_vs_M3_off_J=round(d_off.mean(), 1),
                        pct_vs_M3_on=round(pct_on, 2), pct_vs_M3_off=round(pct_off, 2),
                        dilution_factor=round(pct_off / pct_on, 3) if pct_on else np.nan)
        rows.append(row)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(D, "dilution_S5.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    L.append("\nDilution table (means over 20 seeds, J). % only vs M3 (see header); M7 = mean of 3 actors.")
    L.append(f"{'method':<6}{'total ON':>11}{'total OFF':>11}{'AUV term':>10}{'Δ vs M3 (J)':>13}{'% vs M3 ON':>12}{'% vs M3 OFF':>13}{'OFF/ON':>8}")
    for r in rows:
        L.append(f"{r['method']:<6}{r['total_on_J']:>11.1f}{r['total_off_J']:>11.1f}{r['auv_term_J']:>10.1f}"
                 + (f"{r['diff_vs_M3_on_J']:>13.1f}{r['pct_vs_M3_on']:>12.2f}{r['pct_vs_M3_off']:>13.2f}{r['dilution_factor']:>8.3f}"
                    if r["method"] != REF else f"{'(reference)':>13}"))
    txt = "\n".join(L)
    with open(os.path.join(D, "table_S5.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
