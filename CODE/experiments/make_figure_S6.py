"""S6 figure for the paper: deadline success against the link level, one panel per load (lambda 0.4, 1.0, 1.4).
Reads RESULTS/S6/per_seed_S6.csv (stats_S6.py). Mean over the 20 evaluation seeds; error bars = 95 % t-interval;
M7 = mean of its 3 actors per seed. Writes PAPER/figures/S6_success_vs_link.pdf (IEEE page width, 7.2 in) and
PAPER/figures/S6_figure_data.csv.   Run: python3 CODE/experiments/make_figure_S6.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "PAPER" / "figures"
# same method order, names, colours, markers and dashes as make_paper_figures.py
METH = ["M1", "M2", "M3", "M3all", "M4", "M5", "M6", "M7"]
SHORT = {"M1": "M1 local", "M2": "M2 nearest", "M3": "M3 greedy", "M3all": "M3-all greedy", "M4": "M4 tier rule",
         "M5": "M5 MCMF", "M6": "M6 Lyapunov", "M7": "M7 DDPG"}
STY = {"M1": ("#999999", "o", (0, (1, 1))), "M2": ("#555555", "s", (0, (3, 1))), "M3": ("#000000", "^", "-"),
       "M3all": ("#D55E00", "*", (0, (2, 1))), "M4": ("#E69F00", "v", (0, (5, 2))), "M5": ("#0072B2", "D", "-"),
       "M6": ("#009E73", "P", "-"), "M7": ("#CC79A7", "X", (0, (3, 1, 1, 1)))}
LEVELS = ["L0", "L1", "L2", "L3"]
XLAB = ["L0\nideal", "L1\nloss +\nshadowing", "L2\n+ interf.\nG 10 dB", "L3\n+ interf.\nG 0 dB"]
plt.rcParams.update({"font.family": "sans-serif",   # 6 Dec: Liberation Sans (TrueType, Helvetica/Arial metrics) so
                     "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],  # PDFs embed it cleanly
                     "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
                     "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.titlelocation": "left"})


def summarise():
    d = pd.read_csv(ROOT / "RESULTS" / "S6" / "per_seed_S6.csv")
    g = d.groupby(["level", "lam", "method"]).success_pct
    out = pd.DataFrame({"mean": g.mean(), "ci95": g.apply(lambda x: stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1)
                                                         / np.sqrt(len(x))), "n": g.count()}).reset_index()
    assert (out.n == 20).all()
    return out


def main(path=OUT / "S6_success_vs_link.pdf"):
    a = summarise()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True, gridspec_kw=dict(wspace=0.06))
    off = dict(zip(METH, np.linspace(-0.21, 0.21, len(METH))))
    for ax, lam in zip(axes, (0.4, 1.0, 1.4)):
        for m in METH:
            s = a[(a.lam == lam) & (a.method == m)].set_index("level").loc[LEVELS]
            c, mk, ls = STY[m]
            ax.errorbar(np.arange(4) + off[m], s["mean"], yerr=s["ci95"], color=c, marker=mk, ls=ls, lw=1.0,
                        ms=3.6, capsize=1.4, elinewidth=0.7, label=SHORT[m])
        ax.set_xticks(range(4))
        ax.set_xticklabels(XLAB)
        ax.set_title(f"Load λ = {lam:.1f}")
        ax.set_ylim(0, 103)
        ax.margins(x=0.05)
    axes[0].set_ylabel("Deadline success (%)")
    for ax, letter in zip(axes, "abc"):
        ax.text(-0.10 if letter == "a" else -0.04, 1.10, letter, transform=ax.transAxes, fontsize=10,
                fontweight="bold", va="bottom")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.99), frameon=False, handlelength=1.8,
               columnspacing=0.8, handletextpad=0.3)
    fig.savefig(path)
    a.to_csv(OUT / "S6_figure_data.csv", index=False)
    return fig


if __name__ == "__main__":
    main()
    print("written:", OUT / "S6_success_vs_link.pdf")
