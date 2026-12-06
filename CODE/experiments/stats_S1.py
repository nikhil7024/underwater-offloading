"""Day 7 – statistics for S1 (EXPERIMENTS.md §3–§4). Reads RESULTS/S1/<M#>/seed<k>/summary.json only.
Per method and metric: mean over the 20 evaluation seeds, 95 % CI = mean ± t(0.975, n−1)·s/√n.
M7 = mean of its 3 training-seed actors on each evaluation seed (one paired value per seed, rule m7_seeds.txt);
the spread across actors is reported separately.
Best method per metric: highest mean success; lowest mean energy, delay, decision time.
Paired two-sided Wilcoxon signed-rank vs. the best method (pairs = seeds), Holm over the comparisons with the best of each metric (at most 7).
Variant: exact (scipy method="exact") when the paired differences have no zeros and no tied |d|; otherwise
zero_method="wilcox" (zeros dropped) with the tie-corrected normal approximation (method="approx") – stated per row.
Median paired difference = median(method − best).
Note: mean delay is over SUCCESSFUL tasks only (EXPERIMENTS §3), so a method that drops slow tasks can show a low delay.
Added after the audit of 3 Dec (#7): "time to completion, failures at deadline" = mean over ALL tasks of
(finish − arrival) for successful tasks and (deadline − arrival) = 120 s for failed ones (dropped at the deadline).
Ties (#3): every method whose mean equals the best mean (|diff| <= 1e-9) is marked best; the first of them is the
reference for the tests, and the other tied methods are listed as "tied best" (no test). Ceiling (#4): a note is printed
when the best method has zero spread (e.g. 100 % on every seed) – the test then has little power.
Energy label (#13): the component "auv_hover" contains the AUV hotel load while hovering.
Outputs: RESULTS/S1/table_S1.csv, wilcoxon_S1.csv, energy_breakdown_S1.csv, per_seed_S1.csv, m7_actors_S1.csv, table_S1.txt
"""
import csv
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
D = os.path.join(ROOT, "RESULTS", "S1")
SEEDS = list(range(1000, 1020))
# review_1 #2 (4 Dec): M4 runs A14's tier rule without A14's Stackelberg game (whole tasks, one buoy), so it is a
# reduced variant, not the published method, and is left out of the reference-vs-published comparison.
REFERENCE = ("M1", "M2", "M3", "M3all")
PUBLISHED = ("M5", "M6", "M7")
METHODS = ["M1", "M2", "M3", "M3all", "M4", "M5", "M6", "M7"]   # M3all added 4 Dec (review_1 #1)
METRICS = [("success_pct", "Deadline success", "%", max), ("energy_kj", "Total energy", "kJ", min),
           ("delay_s", "Mean delay (successful tasks)", "s", min),
           ("time_all_s", "Time to completion, failures at deadline", "s", min),
           ("decide_ms", "Decision time per slot", "ms", min)]


def load(path):
    with open(os.path.join(path, "summary.json")) as f:
        s = json.load(f)
    t = pd.read_csv(os.path.join(path, "tasks.csv"))
    t_all = np.where(t["success"], t["finish_s"] - t["arrival_s"], t["deadline_s"] - t["arrival_s"]).mean()
    return dict(success_pct=100 * s["success_rate"], energy_kj=s["total_energy_j"] / 1e3,
                delay_s=s["mean_delay_success_s"], time_all_s=float(t_all), decide_ms=1e3 * s["decide_s_mean"],
                energy=s["energy_j"],
                targets=s["targets"], n_tasks=s["n_tasks"])


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        adj[k] = run
    return adj


def main():
    per = {m: {} for m in METHODS}       # per[m][metric] = array over seeds
    comp = {m: {} for m in METHODS}      # energy components, mean over seeds (J)
    tgt = {m: {} for m in METHODS}
    actors = []
    for m in METHODS:
        rows = []
        for s in SEEDS:
            if m == "M7":
                rs = [load(os.path.join(D, "M7", f"actor_s{j}", f"seed{s}")) for j in range(3)]
                for j, r in enumerate(rs):
                    actors.append(dict(actor=j, seed=s, **{k: r[k] for k, *_ in METRICS}))
                r = {k: float(np.mean([x[k] for x in rs])) for k, *_ in METRICS}
                r["energy"] = {c: float(np.mean([x["energy"][c] for x in rs])) for c in rs[0]["energy"]}
                r["targets"] = {t: float(np.mean([x["targets"].get(t, 0) for x in rs])) for t in
                                set().union(*[x["targets"] for x in rs])}
                r["n_tasks"] = rs[0]["n_tasks"]
            else:
                r = load(os.path.join(D, m, f"seed{s}"))
            rows.append(r)
        for k, *_ in METRICS:
            per[m][k] = np.array([r[k] for r in rows])
        for c in rows[0]["energy"]:
            comp[m][c] = float(np.mean([r["energy"].get(c, 0.0) for r in rows]))
        for r in rows:
            for t, v in r["targets"].items():
                tgt[m][t] = tgt[m].get(t, 0.0) + v / len(SEEDS)
    n = len(SEEDS)
    tq = stats.t.ppf(0.975, n - 1)
    # table
    table, wil = [], []
    best, tied = {}, {}
    for k, name, unit, pick in METRICS:
        means = {m: per[m][k].mean() for m in METHODS}
        top = pick(means.values())
        tied[k] = [m for m in METHODS if abs(means[m] - top) <= 1e-9]
        best[k] = tied[k][0]
    for m in METHODS:
        row = dict(method=m)
        for k, *_ in METRICS:
            x = per[m][k]
            row[k + "_mean"] = x.mean()
            row[k + "_ci95"] = tq * x.std(ddof=1) / np.sqrt(n)
        table.append(row)
    for k, name, unit, pick in METRICS:
        b = best[k]
        res = []
        for m in METHODS:
            if m in tied[k]:
                continue
            d = per[m][k] - per[b][k]
            nz = d[d != 0]
            exact = len(nz) == len(d) and len(np.unique(np.abs(np.round(nz, 12)))) == len(nz)
            if len(nz) == 0:
                p, variant = 1.0, "all differences zero"
            elif exact:
                p, variant = stats.wilcoxon(per[m][k], per[b][k], method="exact").pvalue, "exact"
            else:
                p = stats.wilcoxon(per[m][k], per[b][k], zero_method="wilcox", method="approx").pvalue
                variant = f"approx (zeros {int((d == 0).sum())}, tied |d| {len(nz) - len(np.unique(np.abs(np.round(nz, 12))))})"
            res.append(dict(metric=k, best=b, method=m, median_diff=float(np.median(d)),
                            mean_diff=float(d.mean()), n_better_than_best=int((d > 0).sum() if pick is max else (d < 0).sum()),
                            p=float(p), variant=variant))
        for r, pa in zip(res, holm([r["p"] for r in res])):
            r["p_holm"] = float(pa)
        wil += res
    # write
    def wcsv(fn, rows):
        with open(os.path.join(D, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    wcsv("table_S1.csv", [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in table])
    wcsv("wilcoxon_S1.csv", wil)
    comps = sorted(set().union(*[comp[m] for m in METHODS]))
    wcsv("energy_breakdown_S1.csv", [dict(method=m, **{c: round(comp[m].get(c, 0.0), 1) for c in comps},
                                          total=round(sum(comp[m].values()), 1),
                                          non_hover=round(sum(comp[m].values()) - comp[m].get("auv_hover", 0), 1))
                                     for m in METHODS])
    wcsv("per_seed_S1.csv", [dict(method=m, seed=s, **{k: round(float(per[m][k][i]), 6) for k, *_ in METRICS})
                             for m in METHODS for i, s in enumerate(SEEDS)])
    wcsv("m7_actors_S1.csv", actors)
    # text
    L = [__doc__, f"n = {n} evaluation seeds, t(0.975,{n-1}) = {tq:.4f}", ""]
    L.append(f"{'method':<6}" + "".join(f"{name[:22]:>26}" for _, name, *_ in METRICS))
    for r in table:
        L.append(f"{r['method']:<6}" + "".join(f"{r[k+'_mean']:>16.3f} ± {r[k+'_ci95']:<7.3f}" for k, *_ in METRICS))
    L.append("\nBest per metric (all tied methods listed): " + ", ".join(f"{k} {'='.join(tied[k])}" for k, *_ in METRICS))
    for k, *_ in METRICS:
        if per[best[k]][k].std() == 0:
            L.append(f"CEILING NOTE: {k}: best ({'='.join(tied[k])}) has zero spread over seeds "
                     f"({per[best[k]][k][0]:.3f} on every seed); tests against it have little power.")
    L.append(f"\n{'metric':<12}{'method':<7}{'vs':<5}{'median d':>12}{'mean d':>12}{'#seeds better':>15}{'p':>12}{'p_Holm':>12}  variant")
    for r in wil:
        L.append(f"{r['metric']:<12}{r['method']:<7}{r['best']:<5}{r['median_diff']:>12.4f}{r['mean_diff']:>12.4f}"
                 f"{r['n_better_than_best']:>15}{r['p']:>12.3g}{r['p_holm']:>12.3g}  {r['variant']}")
    L.append("\nEnergy by component, mean over seeds (J):")
    L.append(f"{'method':<6}" + "".join(f"{c:>20}" for c in comps) + f"{'total':>10}{'non-hover':>11}")
    for m in METHODS:
        tot = sum(comp[m].values())
        L.append(f"{m:<6}" + "".join(f"{comp[m].get(c,0):>20.1f}" for c in comps) + f"{tot:>10.1f}{tot-comp[m].get('auv_hover',0):>11.1f}")
    L.append("\nTask targets, mean tasks per seed:")
    for m in METHODS:
        L.append(f"{m:<6}" + ", ".join(f"{t} {v:.1f}" for t, v in sorted(tgt[m].items(), key=lambda x: str(x[0]))))
    a = {}
    for r in actors:
        a.setdefault(r["actor"], []).append(r["success_pct"])
    L.append("\nM7 per actor, mean success over seeds: " +
             ", ".join(f"actor_s{j} {np.mean(v):.2f} %" for j, v in sorted(a.items())) +
             f"; sd across actors {np.std([np.mean(v) for v in a.values()], ddof=1):.2f}")
    # every reference method vs every published method (REFERENCE x PUBLISHED above), EXPERIMENTS §4 last bullet
    bvp = []
    for k, name, unit, pick in METRICS[:4]:
        res = []
        for b in REFERENCE:
            for m in PUBLISHED:
                d = per[b][k] - per[m][k]
                nz = d[d != 0]
                exact = len(nz) == len(d) and len(np.unique(np.abs(np.round(nz, 12)))) == len(nz)
                p = stats.wilcoxon(per[b][k], per[m][k], method="exact" if exact else "approx").pvalue
                better = (d.mean() > 0) if pick is max else (d.mean() < 0)
                res.append(dict(metric=k, reference=b, published=m, ref_mean=round(per[b][k].mean(), 4),
                                pub_mean=round(per[m][k].mean(), 4), mean_diff=round(float(d.mean()), 4),
                                median_diff=round(float(np.median(d)), 4), reference_better=bool(better),
                                p=float(p), variant="exact" if exact else "approx"))
        for r, pa in zip(res, holm([r["p"] for r in res])):
            r["p_holm"] = float(pa)
        bvp += res
    wcsv("baseline_vs_published_S1.csv", bvp)
    L.append("\nReference (M1, M2, M3, M3all) vs published (M5, M6, M7), Holm over 12 per metric; rows where the reference is better:")
    for r in bvp:
        if r["reference_better"]:
            L.append(f"  {r['metric']:<12}{r['reference']} {r['ref_mean']:.3f} vs {r['published']} {r['pub_mean']:.3f}"
                     f"  (median d {r['median_diff']:+.3f}, p_Holm {r['p_holm']:.3g}, {r['variant']})")
    txt = "\n".join(L)
    with open(os.path.join(D, "table_S1.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
