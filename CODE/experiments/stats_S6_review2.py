"""Statistics for the review-2 S6 sensitivity runs (run_S6_review2.py), lambda 1.0, seeds 1000-1019.
N1 retry limit: per level (L2, L3) and ARQ variant (unlimited = RESULTS/S6; R = 3; R = 1): mean success ± 95 % t-CI,
   share of transmissions that gave up (R) or can never finish (unlimited); paired Wilcoxon of M3 vs M3all, M5, M6
   (Holm over the 3 comparisons per variant), median paired difference (M3 minus other); and the change of each
   method's success from unlimited ARQ (paired Wilcoxon, Holm over the 4 methods per level and variant).
N3 processing gain: G = 0 (= L3) and 10 dB (= L2) from RESULTS/S6, 20 and 30 dB from RESULTS/S6_review2; same
   table and M3-vs-others tests.
Outputs: RESULTS/S6_review2/retry_S6.csv, gain_S6.csv, tests_S6_review2.csv, table_S6_review2.txt.
Run: python3 CODE/experiments/stats_S6_review2.py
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
from stats_S2 import holm, wtest  # noqa: E402

S6, RV = os.path.join(ROOT, "RESULTS", "S6"), os.path.join(ROOT, "RESULTS", "S6_review2")
SEEDS = list(range(1000, 1020))
METH = ["M3", "M3all", "M5", "M6"]


def runs(path):
    succ, gave, never = [], [], []
    for s in SEEDS:
        j = json.load(open(os.path.join(path, f"seed{s}", "summary.json")))
        succ.append(100 * j["success_rate"])
        gave.append(j["link"].get("share_gave_up", 0.0))
        never.append(j["link"]["share_never_finish"])
    return np.array(succ), float(np.mean(gave)), float(np.mean(never))


def ci(x):
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def block(name, paths, out, tests, L, ref=None):
    """paths: method -> folder; ref: method -> success array of the unlimited-ARQ variant (or None)."""
    d = {m: runs(paths[m]) for m in METH}
    L.append(f"\n--- {name}")
    for m in METH:
        x, g, nv = d[m]
        row = dict(variant=name, method=m, success_mean=float(x.mean()), success_ci95=ci(x), share_gave_up=g,
                   share_never_finish=nv)
        if ref is not None:
            row["change_vs_unlimited_mean"] = float((x - ref[m]).mean())
        out.append(row)
        L.append(f"  {m:<6} {x.mean():6.2f} ± {ci(x):5.2f} %   gave up {g:.3f}   never finish {nv:.3f}"
                 + (f"   change vs unlimited {row['change_vs_unlimited_mean']:+6.2f}" if ref is not None else ""))
    res = []
    for m in ("M3all", "M5", "M6"):
        dd = d["M3"][0] - d[m][0]
        p, var = wtest(d["M3"][0], d[m][0])
        res.append(dict(variant=name, test=f"M3 - {m}", median_diff=float(np.median(dd)), mean_diff=float(dd.mean()),
                        p=p, variant_test=var))
    for r, ph in zip(res, holm([r["p"] for r in res])):
        r["p_holm"] = ph
        L.append(f"  {r['test']:<10} median {r['median_diff']:+6.2f}  mean {r['mean_diff']:+6.2f}  p_Holm {ph:.2g}")
    tests += res
    if ref is not None:
        res = []
        for m in METH:
            dd = d[m][0] - ref[m]
            p, var = wtest(d[m][0], ref[m])
            res.append(dict(variant=name, test=f"{m} vs unlimited", median_diff=float(np.median(dd)),
                            mean_diff=float(dd.mean()), p=p, variant_test=var))
        for r, ph in zip(res, holm([r["p"] for r in res])):
            r["p_holm"] = ph
            L.append(f"  {r['test']:<18} median {r['median_diff']:+6.2f}  p_Holm {ph:.2g}")
        tests += res
    return {m: d[m][0] for m in METH}


def main():
    retry, gain, tests, L = [], [], [], [__doc__]
    for lev in ("L2", "L3"):
        base = {m: os.path.join(S6, f"{lev}_lam1.0", m) for m in METH}
        ref = block(f"{lev} unlimited", base, retry, tests, L)
        for r in (3, 1):
            block(f"{lev} R={r}", {m: os.path.join(RV, f"{lev}_R{r}", m) for m in METH}, retry, tests, L, ref)
    for g, src in ((0, os.path.join(S6, "L3_lam1.0")), (10, os.path.join(S6, "L2_lam1.0")),
                   (20, os.path.join(RV, "G20")), (30, os.path.join(RV, "G30"))):
        block(f"G={g} dB", {m: os.path.join(src, m) for m in METH}, gain, tests, L)
    for fn, rows in (("retry_S6.csv", retry), ("gain_S6.csv", gain), ("tests_S6_review2.csv", tests)):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(RV, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    open(os.path.join(RV, "table_S6_review2.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[1:]))


if __name__ == "__main__":
    main()
