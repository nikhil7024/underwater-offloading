"""Statistics for S6 (link realism; EXPERIMENTS.md §3–§4 procedure, as stats_S2.py). Reads RESULTS/S6/.
Per link level (L0–L3) and lambda (0.4, 1.0, 1.4):
  1. mean ± 95 % t-interval over the 20 evaluation seeds of success, energy without the AUV hover term (kJ) and
     T_all (time to completion, failures at the deadline); M7 = mean of its 3 actors per seed;
  2. paired two-sided Wilcoxon signed-rank vs the best method (Holm over the comparisons with the best, per metric
     and setting), median paired difference;
  3. change from the ideal link: success(Lx) − success(L0) per method and seed, paired Wilcoxon (Holm over the
     8 methods per level and lambda);
  4. the route-set question of the paper: M3 (nearest AUV) vs M3-all and M6 (any AUV), paired Wilcoxon (Holm over
     the 2 comparisons per setting);
  5. link statistics from summary.json["link"] (median SINR, 10th-percentile SINR, mean packet error rate, median
     airtime factor, share of transmissions that can never finish), mean over seeds (M7: over actors too).
     NOTE (review 2 N9, 6 Dec): these are per-run statistics averaged over seeds, which one run can dominate
     (e.g. the airtime-factor median). Quote link statistics only from RESULTS/S6/link_stats_pooled_S6.csv
     (pooled over all transmissions; pooled_link_stats_S6.py).
Minimum effect for a "win" (as S1–S5): >= 1 point of success; for M7 also above its training-seed spread.
Outputs: RESULTS/S6/table_S6.csv, wilcoxon_S6.csv, change_vs_L0_S6.csv, route_set_S6.csv, link_stats_S6.csv,
per_seed_S6.csv, table_S6.txt.   Run: python3 CODE/experiments/stats_S6.py
"""
import csv
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from stats_S2 import holm, load, wtest  # noqa: E402

D = os.path.join(ROOT, "RESULTS", "S6")
LEVELS = ["L0", "L1", "L2", "L3"]
LAMBDAS = [0.4, 1.0, 1.4]
SEEDS = list(range(1000, 1020))
ALL = ["M1", "M2", "M3", "M3all", "M4", "M5", "M6", "M7"]
METRICS = [("success_pct", max), ("energy_nh_kj", min), ("time_all_s", min)]
LINK = ["sinr_db_median", "sinr_db_p10", "per_mean", "airtime_factor_median", "share_never_finish"]


def one(path):
    r = load(path)
    s = json.load(open(os.path.join(path, "summary.json")))
    r["energy_nh_kj"] = (s["total_energy_j"] - s["energy_j"].get("auv_hover", 0.0)) / 1e3
    r["link"] = s.get("link", {})
    return r


def setting(lev, lam):
    base = os.path.join(D, f"{lev}_lam{lam:.1f}")
    per, link, spread = {}, {}, None
    for m in ALL:
        rows, lrows = [], []
        for s in SEEDS:
            if m == "M7":
                rs = [one(os.path.join(base, "M7", f"actor_s{j}", f"seed{s}")) for j in range(3)]
                rows.append({k: float(np.mean([x[k] for x in rs])) for k, _ in METRICS} | {"_actors": rs})
                lrows += [x["link"] for x in rs]
            else:
                x = one(os.path.join(base, m, f"seed{s}"))
                rows.append(x)
                lrows.append(x["link"])
        per[m] = {k: np.array([r[k] for r in rows], float) for k, _ in METRICS}
        link[m] = {k: float(np.nanmean([lr.get(k, np.nan) if lr.get(k) is not None else np.nan for lr in lrows]))
                   if any(k in lr for lr in lrows) else np.nan for k in LINK}
        if m == "M7":
            a = np.array([[x["success_pct"] for x in r["_actors"]] for r in rows])   # seeds x actors
            spread = float(np.std(a.mean(axis=0), ddof=1))
    return per, link, spread


def ci(x):
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def main():
    table, wil, chg, rs, lk, ps = [], [], [], [], [], []
    L = [__doc__]
    cache = {(lev, lam): setting(lev, lam) for lev in LEVELS for lam in LAMBDAS}
    for (lev, lam), (per, link, spread) in cache.items():
        L.append(f"\n=== {lev}, lambda {lam:.1f}  (M7 training-seed sd of success {spread:.2f} points)")
        for m in ALL:
            row = dict(level=lev, lam=lam, method=m)
            for k, _ in METRICS:
                row[k + "_mean"], row[k + "_ci95"] = float(per[m][k].mean()), float(ci(per[m][k]))
            table.append(row)
            lk.append(dict(level=lev, lam=lam, method=m, **link[m]))
            for i, s in enumerate(SEEDS):
                ps.append(dict(level=lev, lam=lam, method=m, seed=s, **{k: float(per[m][k][i]) for k, _ in METRICS}))
            L.append(f"  {m:<6} success {row['success_pct_mean']:6.2f} ± {row['success_pct_ci95']:5.2f} %   "
                     f"energy {row['energy_nh_kj_mean']:6.2f} kJ   T_all {row['time_all_s_mean']:6.1f} s   "
                     f"SINR med {link[m]['sinr_db_median']:6.1f} dB  p10 {link[m]['sinr_db_p10']:6.1f} dB  "
                     f"PER {link[m]['per_mean']:.3f}  airtime x{link[m]['airtime_factor_median']:.2f}  "
                     f"never {link[m]['share_never_finish']:.3f}")
        for k, pick in METRICS:
            means = {m: per[m][k].mean() for m in ALL}
            top = pick(means.values())
            tied = [m for m in ALL if abs(means[m] - top) <= 1e-9]
            b = tied[0]
            res = []
            for m in ALL:
                if m in tied:
                    continue
                p, var = wtest(per[m][k], per[b][k])
                d = per[m][k] - per[b][k]
                res.append(dict(level=lev, lam=lam, metric=k, best=b, tied="=".join(tied), method=m,
                                median_diff=float(np.median(d)), mean_diff=float(d.mean()), p=p, variant=var))
            for r, pa in zip(res, holm([r["p"] for r in res]) if res else []):
                r["p_holm"] = float(pa)
            wil += res
            if k == "success_pct":
                L.append(f"  best success: {'='.join(tied)}; " + "; ".join(
                    f"{r['method']} {r['median_diff']:+.2f} (p_Holm {r['p_holm']:.2g})" for r in res))
        # route-set question
        res = []
        for m in ("M3all", "M6"):
            d = per["M3"]["success_pct"] - per[m]["success_pct"]
            p, var = wtest(per["M3"]["success_pct"], per[m]["success_pct"])
            res.append(dict(level=lev, lam=lam, comparison=f"M3 - {m}", mean_diff=float(d.mean()),
                            median_diff=float(np.median(d)), p=p, variant=var))
        for r, pa in zip(res, holm([r["p"] for r in res])):
            r["p_holm"] = float(pa)
            L.append(f"  route set: {r['comparison']} success {r['mean_diff']:+.2f} points "
                     f"(median {r['median_diff']:+.2f}, p_Holm {r['p_holm']:.2g})")
        rs += res
    # change from the ideal link
    for lev in LEVELS[1:]:
        for lam in LAMBDAS:
            res = []
            for m in ALL:
                x, y = cache[(lev, lam)][0][m]["success_pct"], cache[("L0", lam)][0][m]["success_pct"]
                p, var = wtest(x, y)
                res.append(dict(level=lev, lam=lam, method=m, mean_change=float((x - y).mean()),
                                median_change=float(np.median(x - y)), p=p, variant=var))
            for r, pa in zip(res, holm([r["p"] for r in res])):
                r["p_holm"] = float(pa)
            chg += res
    L.append("\nChange of success from the ideal link (points, mean over seeds; p_Holm over the 8 methods):")
    for r in chg:
        L.append(f"  {r['level']} lam {r['lam']:.1f} {r['method']:<6} {r['mean_change']:+7.2f}  (p_Holm {r['p_holm']:.2g})")

    def wcsv(fn, rows):
        with open(os.path.join(D, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    for fn, rows in (("table_S6.csv", table), ("wilcoxon_S6.csv", wil), ("change_vs_L0_S6.csv", chg),
                     ("route_set_S6.csv", rs), ("link_stats_S6.csv", lk), ("per_seed_S6.csv", ps)):
        wcsv(fn, rows)
    txt = "\n".join(L)
    with open(os.path.join(D, "table_S6.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
