"""Minimum-effect rule for "reference method beats published method" (added 4 Dec 2026 after the full review, #2).
A difference counts as a WIN only if (i) p_Holm < 0.05 in RESULTS/S#/baseline_vs_published_S#.csv and
(ii) |mean difference| >= 1 point of success, 1 s of delay or T_all, 0.1 kJ of energy, and (iii) when the published
method is M7, |mean difference| is also larger than the spread (sd) of M7's 3 training-seed actors at that setting.
Rule written after the results were seen (review #2) – stated as such in the paper.
Output: RESULTS/baseline_wins_thresholded.csv with verdict win / significant but below threshold / not significant.
Run: python3 CODE/experiments/baseline_wins.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "RESULTS"
TH = {"success_pct": 1.0, "time_all_s": 1.0, "delay_s": 1.0, "energy_kj": 0.1}   # points, s, s, kJ
EXPS = (("S1", None), ("S2", "lam"), ("S3", "scale"), ("S4", "B_kHz"))


def main():
    rows = []
    for e, key in EXPS:
        b = pd.read_csv(R / e / f"baseline_vs_published_{e}.csv")
        m7 = pd.read_csv(R / e / f"m7_actors_{e}.csv")
        b["setting"] = b[key].astype(str) if key else "-"
        for _, r in b[b.reference_better].iterrows():
            th = TH[r.metric]
            sig = r.p_holm < 0.05
            big = abs(r.mean_diff) >= th
            s_act = np.nan
            if r.published == "M7":
                sub = m7 if not key else m7[m7[key].astype(str) == r.setting]
                s_act = sub.groupby("actor")[r.metric].mean().std(ddof=1)
                big = big and abs(r.mean_diff) > s_act
            rows.append(dict(exp=e, setting=r.setting, metric=r.metric, reference=r.reference, published=r.published,
                             ref_mean=r.ref_mean, pub_mean=r.pub_mean, mean_diff=r.mean_diff, p_holm=r.p_holm,
                             m7_actor_sd=s_act, threshold=th,
                             verdict="win" if sig and big else
                             ("significant but below threshold" if sig else "not significant")))
    t = pd.DataFrame(rows)
    t.to_csv(R / "baseline_wins_thresholded.csv", index=False)
    print(t.groupby(["metric", "verdict"]).size().to_string())


if __name__ == "__main__":
    main()
