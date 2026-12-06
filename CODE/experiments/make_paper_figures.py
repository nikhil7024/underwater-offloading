"""Day 8 – paper figures from RESULTS/S2 and RESULTS/S4 (STUDY_PLAN §6 Day 8; EXPERIMENTS §5–§6).
Reads only summary.json files; M7 = mean of its 3 training-seed actors per evaluation seed.
Writes PAPER/figures/S2_success_energy_vs_load.pdf and PAPER/figures/S4_success_vs_bandwidth.pdf
(one IEEE column, 3.5 in). Error bars = 95 % t-interval of the mean over the 20 evaluation seeds.
Run: python3 CODE/experiments/make_paper_figures.py
"""
import glob
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES, OUT = ROOT / "RESULTS", ROOT / "PAPER" / "figures"
METH = ["M1", "M2", "M3", "M3all", "M4", "M5", "M6", "M7"]   # M3all added 4 Dec (review_1 #1)
SHORT = {"M1": "M1 local", "M2": "M2 nearest", "M3": "M3 greedy", "M3all": "M3-all greedy", "M4": "M4 A14 rule", "M5": "M5 MCMF",
         "M6": "M6 Lyapunov", "M7": "M7 DDPG"}
# Okabe-Ito colours (colour-vision safe) + marker + dash pattern, so a greyscale print stays readable
STY = {"M1": ("#999999", "o", (0, (1, 1))), "M2": ("#555555", "s", (0, (3, 1))), "M3": ("#000000", "^", "-"),
       "M3all": ("#D55E00", "*", (0, (2, 1))),
       "M4": ("#E69F00", "v", (0, (5, 2))), "M5": ("#0072B2", "D", "-"), "M6": ("#009E73", "P", "-"),
       "M7": ("#CC79A7", "X", (0, (3, 1, 1, 1)))}
plt.rcParams.update({"font.family": "sans-serif",   # 6 Dec: Liberation Sans (TrueType, Helvetica/Arial metrics) so
                     "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],  # PDFs embed it cleanly
                     "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 400,
                     "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def per_seed(base):
    """per (setting, method, seed): success %, energy without the AUV hover+hotel term (kJ)."""
    rows = []
    for f in glob.glob(str(base / "**" / "summary.json"), recursive=True):
        p = Path(f).relative_to(base).parts
        s = json.load(open(f))
        rows.append(dict(setting=p[0], method=p[1], seed=s["seed"], succ=100 * s["success_rate"],
                         e=(s["total_energy_j"] - s["energy_j"].get("auv_hover", 0)) / 1e3))
    return pd.DataFrame(rows).groupby(["setting", "method", "seed"], as_index=False)[["succ", "e"]].mean()


def mci(x):
    x = np.asarray(x)
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def summarise(d, key):
    g = d.groupby(["method", key])
    out = pd.DataFrame({"sm": g.succ.apply(lambda x: mci(x)[0]), "sc": g.succ.apply(lambda x: mci(x)[1]),
                        "em": g.e.apply(lambda x: mci(x)[0]), "ec": g.e.apply(lambda x: mci(x)[1]),
                        "n": g.seed.count()}).reset_index()
    assert (out.n == 20).all(), "expected 20 evaluation seeds per point"
    return out


def legend_above(ax):
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.45, 1.02), handlelength=1.8, columnspacing=0.5,
              handletextpad=0.3, labelspacing=0.25, frameon=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    kw0 = dict(lw=1.1, ms=3.6, capsize=1.6, elinewidth=0.7)
    # ---- S2: success and energy excl. AUV hover vs lambda
    d2 = per_seed(RES / "S2")
    d2["lam"] = d2.setting.str[3:].astype(float)
    a2 = summarise(d2, "lam")
    off = dict(zip(METH, np.linspace(-0.024, 0.024, len(METH))))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.3, 4.7), sharex=True, gridspec_kw=dict(hspace=0.12))
    for m in METH:
        a = a2[a2.method == m].sort_values("lam")
        c, mk, ls = STY[m]
        ax1.errorbar(a.lam + off[m], a.sm, yerr=a.sc, color=c, marker=mk, ls=ls, label=SHORT[m], **kw0)
        ax2.errorbar(a.lam + off[m], a.em, yerr=a.ec, color=c, marker=mk, ls=ls, label=SHORT[m], **kw0)
    ax1.set_ylabel("Deadline success (%)")
    ax1.set_ylim(0, 103)
    ax2.set_ylabel("Energy excl. AUV hover (kJ)")
    ax2.set_xlabel("Arrival rate λ (tasks per node per slot)")
    ax2.set_ylim(0, None)
    ax2.set_xticks([0.1, 0.4, 0.8, 1.0, 1.2, 1.4, 1.6])
    ax2.set_xticklabels(["0.1", "0.4", "0.8", "1.0", "1.2", "1.4", "1.6"])
    for ax in (ax1, ax2):
        ax.margins(x=0.03)
    legend_above(ax1)
    for ax, letter, dy in ((ax1, "a", 1.2), (ax2, "b", 1.02)):
        ax.text(-0.18, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.savefig(OUT / "S2_success_energy_vs_load.pdf")
    plt.close(fig)
    # ---- S4: success vs bandwidth
    d4 = per_seed(RES / "S4")
    d4["B"] = d4.setting.str[1:-3].astype(float)
    a4 = summarise(d4, "B")
    off4 = dict(zip(METH, np.linspace(-0.35, 0.35, len(METH))))
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    for m in METH:
        a = a4[a4.method == m].sort_values("B")
        c, mk, ls = STY[m]
        ax.errorbar(a.B + off4[m], a.sm, yerr=a.sc, color=c, marker=mk, ls=ls, label=SHORT[m], **kw0)
    ax.set_xlabel("Acoustic bandwidth B (kHz); rate cap 0.869·B")
    ax.set_ylabel("Deadline success (%)")
    ax.set_xticks([2, 10, 16])
    ax.set_ylim(0, 103)
    ax.margins(x=0.05)
    legend_above(ax)
    fig.savefig(OUT / "S4_success_vs_bandwidth.pdf")
    plt.close(fig)
    a2.to_csv(OUT / "S2_figure_data.csv", index=False)
    a4.to_csv(OUT / "S4_figure_data.csv", index=False)
    print("written:", *sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
