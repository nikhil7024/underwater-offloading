"""Day 7 – statistics for S4 (EXPERIMENTS.md §3–§4), one block per bandwidth (2, 10, 16 kHz). Reads RESULTS/S4/B<b>kHz/<M#>/seed<k>/summary.json.
Same rules as stats_S1.py / stats_S2.py, applied at each bandwidth separately (function and loop names still say "lambda"; they hold the bandwidth tag):
  mean over the 20 evaluation seeds, 95 % CI = mean ± t(0.975, n−1)·s/√n;
  M7 = mean of its 3 training-seed actors on each evaluation seed (one paired value per seed); spread across actors reported;
  best per metric: highest mean success; lowest mean energy, delay, decision time;
  paired two-sided Wilcoxon signed-rank vs. the best method (pairs = seeds), Holm over the comparisons of that metric at that lambda;
  exact test when the paired differences have no zeros and no tied |d|, else zero_method="wilcox" + normal approximation
  (stated per row); "all differences zero" -> p = 1.
Methods missing at a lambda (M7 before its retrain) are left out of that lambda's table and tests – listed in the output.
Note: mean delay is over SUCCESSFUL tasks only, so a method that drops slow tasks can show a low delay; a seed with no
successful task has no delay (NaN) and is left out of the delay mean/test for that method (count stated).
Added after the audit of 3 Dec (#7): "time to completion, failures at deadline" = mean over ALL tasks of
(finish − arrival) for successful tasks and (deadline − arrival) = 120 s for failed ones.
Ties (#3): every method whose mean equals the best mean (|diff| <= 1e-9) is marked best; the first is the test
reference, the others are "tied best" (no test). Ceiling (#4): a note when the best has zero spread over seeds.
Energy label (#13): the component "auv_hover" contains the AUV hotel load while hovering.
Outputs (RESULTS/S4/): table_S4.csv, wilcoxon_S4.csv, per_seed_S4.csv, energy_breakdown_S4.csv,
baseline_vs_published_S4.csv, m7_actors_S4.csv, table_S4.txt
"""
import csv
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
D = os.path.join(ROOT, "RESULTS", "S4")
LAMBDAS = ["2", "10", "16"]
SEEDS = list(range(1000, 1020))
ALL = ["M1", "M2", "M3", "M3all", "M4", "M5", "M6", "M7"]   # M3all added 4 Dec (review_1 #1)
# review_1 #2 (4 Dec): M4 = A14's tier rule without its Stackelberg game (whole tasks, one buoy): a reduced variant,
# left out of the reference-vs-published comparison.
REFERENCE = ("M1", "M2", "M3", "M3all")
PUBLISHED = ("M5", "M6", "M7")
METRICS = [("success_pct", "Deadline success", "%", max), ("energy_kj", "Total energy", "kJ", min),
           ("delay_s", "Mean delay (successful tasks)", "s", min),
           ("time_all_s", "Time to completion, failures at deadline", "s", min),
           ("decide_ms", "Decision time per slot", "ms", min)]


def load(path):
    with open(os.path.join(path, "summary.json")) as f:
        s = json.load(f)
    dl = s["mean_delay_success_s"]
    t = pd.read_csv(os.path.join(path, "tasks.csv"))
    t_all = np.where(t["success"], t["finish_s"] - t["arrival_s"], t["deadline_s"] - t["arrival_s"]).mean()
    return dict(success_pct=100 * s["success_rate"], energy_kj=s["total_energy_j"] / 1e3,
                delay_s=np.nan if dl is None else dl, time_all_s=float(t_all), decide_ms=1e3 * s["decide_s_mean"],
                energy=s["energy_j"],
                n_tasks=s["n_tasks"])


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        adj[k] = run
    return adj


def wtest(x, y):
    """Paired two-sided Wilcoxon x vs y; returns p, variant."""
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    d = x - y
    nz = d[d != 0]
    nzr = np.unique(np.abs(np.round(nz, 12)))
    if len(nz) == 0:
        return 1.0, f"all differences zero (n {len(d)})"
    if len(nz) == len(d) and len(nzr) == len(nz):
        return float(stats.wilcoxon(x, y, method="exact").pvalue), f"exact (n {len(d)})"
    p = float(stats.wilcoxon(x, y, zero_method="wilcox", method="approx").pvalue)
    return p, f"approx (n {len(d)}, zeros {int((d == 0).sum())}, tied |d| {len(nz) - len(nzr)})"


def one_lambda(lam):
    tag = lam
    base = os.path.join(D, f"B{tag}kHz")
    methods = [m for m in ALL if os.path.exists(os.path.join(base, m, "seed1000") if m != "M7"
                                                else os.path.join(base, "M7", "actor_s2", f"seed{SEEDS[-1]}"))]
    per, comp, actors = {}, {}, []
    for m in methods:
        rows = []
        for s in SEEDS:
            if m == "M7":
                rs = [load(os.path.join(base, "M7", f"actor_s{j}", f"seed{s}")) for j in range(3)]
                for j, r in enumerate(rs):
                    actors.append(dict(B_kHz=tag, actor=j, seed=s, **{k: r[k] for k, *_ in METRICS}))
                r = {k: float(np.nanmean([x[k] for x in rs])) if not all(np.isnan(x[k]) for x in rs) else np.nan
                     for k, *_ in METRICS}
                r["energy"] = {c: float(np.mean([x["energy"][c] for x in rs])) for c in rs[0]["energy"]}
            else:
                r = load(os.path.join(base, m, f"seed{s}"))
            rows.append(r)
        per[m] = {k: np.array([r[k] for r in rows], float) for k, *_ in METRICS}
        comp[m] = {c: float(np.mean([r["energy"].get(c, 0.0) for r in rows])) for c in rows[0]["energy"]}
    return tag, methods, per, comp, actors


def main():
    tq = {}
    summ, wil, perseed, eb, bvp, act, L = [], [], [], [], [], [], [__doc__]
    for lam in LAMBDAS:
        tag, methods, per, comp, actors = one_lambda(lam)
        act += actors
        missing = [m for m in ALL if m not in methods]
        L.append(f"\n================ B = {tag} kHz ================")
        if missing:
            L.append(f"NOT RUN at this bandwidth: {', '.join(missing)}")
        best, tied = {}, {}
        for k, name, unit, pick in METRICS:
            means = {m: np.nanmean(per[m][k]) for m in methods if not np.all(np.isnan(per[m][k]))}
            top = pick(means.values())
            tied[k] = [m for m in methods if m in means and abs(means[m] - top) <= 1e-9]
            best[k] = tied[k][0]
        L.append(f"{'method':<6}" + "".join(f"{name[:22]:>26}" for _, name, *_ in METRICS))
        for m in methods:
            row = dict(B_kHz=tag, method=m)
            cells = []
            for k, *_ in METRICS:
                x = per[m][k][~np.isnan(per[m][k])]
                n = len(x)
                t = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
                row[k + "_mean"] = round(float(x.mean()), 4) if n else np.nan
                row[k + "_ci95"] = round(float(t * x.std(ddof=1) / np.sqrt(n)), 4) if n > 1 else np.nan
                row[k + "_n"] = n
                cells.append(f"{row[k+'_mean']:>16.3f} ± {row[k+'_ci95']:<7.3f}" + ("" if n == len(SEEDS) else f"(n{n})"))
            summ.append(row)
            L.append(f"{m:<6}" + "".join(cells))
            for i, s in enumerate(SEEDS):
                perseed.append(dict(B_kHz=tag, method=m, seed=s, **{k: round(float(per[m][k][i]), 6) for k, *_ in METRICS}))
            tot = sum(comp[m].values())
            eb.append(dict(B_kHz=tag, method=m, **{c: round(v, 1) for c, v in sorted(comp[m].items())},
                           total=round(tot, 1), non_hover=round(tot - comp[m].get("auv_hover", 0), 1)))
        L.append("Best per metric (all tied methods listed): " + ", ".join(f"{k} {'='.join(tied[k])}" for k, *_ in METRICS))
        for k, *_ in METRICS:
            xb = per[best[k]][k][~np.isnan(per[best[k]][k])]
            if len(xb) and xb.std() == 0:
                L.append(f"CEILING NOTE: {k}: best ({'='.join(tied[k])}) has zero spread over seeds "
                         f"({xb[0]:.3f} on every seed); tests against it have little power.")
        L.append(f"{'metric':<12}{'method':<7}{'vs':<5}{'median d':>12}{'mean d':>12}{'#seeds better':>15}{'p':>12}{'p_Holm':>12}  variant")
        for k, name, unit, pick in METRICS:
            b, res = best[k], []
            for m in methods:
                if m in tied[k]:
                    continue
                p, variant = wtest(per[m][k], per[b][k])
                d = per[m][k] - per[b][k]
                res.append(dict(B_kHz=tag, metric=k, best=b, method=m, median_diff=float(np.nanmedian(d)),
                                mean_diff=float(np.nanmean(d)),
                                n_better_than_best=int(np.nansum(d > 0) if pick is max else np.nansum(d < 0)),
                                p=p, variant=variant))
            for r, pa in zip(res, holm([r["p"] for r in res])):
                r["p_holm"] = float(pa)
                L.append(f"{k:<12}{r['method']:<7}{b:<5}{r['median_diff']:>12.4f}{r['mean_diff']:>12.4f}"
                         f"{r['n_better_than_best']:>15}{r['p']:>12.3g}{r['p_holm']:>12.3g}  {r['variant']}")
            wil += res
        # reference (M1, M2, M3, M3all) vs published (M5, M6, M7) present at this setting
        L.append("Reference (M1, M2, M3, M3all) vs published (M5, M6, M7), Holm over the pairs per metric; rows where the reference is better:")
        for k, name, unit, pick in METRICS[:4]:
            res = []
            for b in REFERENCE:
                for m in PUBLISHED:
                    if m not in methods:
                        continue
                    p, variant = wtest(per[b][k], per[m][k])
                    d = per[b][k] - per[m][k]
                    md = float(np.nanmean(d))
                    res.append(dict(B_kHz=tag, metric=k, reference=b, published=m,
                                    ref_mean=round(float(np.nanmean(per[b][k])), 4),
                                    pub_mean=round(float(np.nanmean(per[m][k])), 4), mean_diff=round(md, 4),
                                    median_diff=round(float(np.nanmedian(d)), 4),
                                    reference_better=bool(md > 0 if pick is max else md < 0), p=p, variant=variant))
            for r, pa in zip(res, holm([r["p"] for r in res])):
                r["p_holm"] = float(pa)
                if r["reference_better"]:
                    L.append(f"  {k:<12}{r['reference']} {r['ref_mean']:.3f} vs {r['published']} {r['pub_mean']:.3f}"
                             f"  (median d {r['median_diff']:+.3f}, p_Holm {r['p_holm']:.3g}, {r['variant']})")
            bvp += res
        if actors:
            a = {}
            for r in actors:
                a.setdefault(r["actor"], []).append(r["success_pct"])
            L.append("M7 per actor, mean success: " + ", ".join(f"actor_s{j} {np.mean(v):.2f} %" for j, v in sorted(a.items()))
                     + f"; sd across actors {np.std([np.mean(v) for v in a.values()], ddof=1):.2f}")

    def wcsv(fn, rows):
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(os.path.join(D, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    wcsv("table_S4.csv", summ)
    wcsv("wilcoxon_S4.csv", wil)
    wcsv("per_seed_S4.csv", perseed)
    wcsv("energy_breakdown_S4.csv", eb)
    wcsv("baseline_vs_published_S4.csv", bvp)
    if act:
        wcsv("m7_actors_S4.csv", act)
    txt = "\n".join(L)
    with open(os.path.join(D, "table_S4.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
