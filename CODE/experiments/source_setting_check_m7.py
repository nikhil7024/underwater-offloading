"""Source-setting check for M7 against [A8] Fig. 7 (p.60640): total weighted cost (delay + energy) vs task data
size for DDPG, Locally and Offloading (A8's AC is not rebuilt).

Setting: CODE/experiments/m7_source_setting_L{10000,100000,1000000}B.json = m7_source_setting.json (A8 Table 2 as far as our simulator
allows) with every task L = 1e4 / 1e5 / 1e6 bytes and 20000 s slots, so no queue carries over between slots (A8's delay
model has none). Within a slot the 4 nodes share the AUV modem first-come-first-served (A8: OFDMA).
M7 = one actor per size, trained 800 episodes with A8's DDPG settings and omega 0.7 (RESULTS/M7_source_setting_fig7/L<B>B/).
Cost per run = (1 - omega) * sum of task delays [s] + omega * dynamic energy [J] (all components except the constant
AUV hover and node listen terms), the quantity A8's reward z(t) sums (FIDELITY_M7). Seeds 0-9 (home check only).

Run: python3 CODE/experiments/source_setting_check_m7.py  ->  RESULTS/source_setting_checks/m7_fig7.txt
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
import sim  # noqa: E402
from methods import LocalOnly, NearestAUV  # noqa: E402
from methods.ddpg import A8DDPG  # noqa: E402
from sim import Assignment, Method  # noqa: E402


class FixedSplit(Method):
    """Every task offloads the fixed fraction a to its nearest AUV (a = 0: local)."""
    name = "fixed split"

    def __init__(self, a):
        self.a = a

    def decide(self, state):
        return {t.id: (Assignment("local") if self.a <= 0 else
                       Assignment("auv", auv=int(state.nearest_auv[t.node]), split=self.a)) for t in state.new_tasks}

OMEGA = 0.7
SIZES = (10000, 100000, 1000000)
SEEDS = range(10)
CONST = ("auv_hover", "node_listen")
# A8 Fig. 7 bar heights read by eye from the PDF page image (the source PDF) (our reading)
A8_FIG7 = {10000: dict(DDPG="≈20", LOCAL="≈25", OFFLOADING="≈35"),
           100000: dict(DDPG="≈175", LOCAL="≈265", OFFLOADING="≈450"),
           1000000: dict(DDPG="≈1770", LOCAL="≈2265", OFFLOADING="≈3000")}


def cost(res):
    sm = res.summary()
    e = sum(v for k, v in sm["energy_j"].items() if k not in CONST)
    d = sum(t["delay_s"] for t in res.tasks)
    return (1 - OMEGA) * d + OMEGA * e, d, e


def fig7_table(lines, suffix, title):
    """DDPG (actor trained on this accounting) vs LOCAL vs OFFLOADING at the three sizes."""
    lines.append(title)
    lines.append(f"{'L [byte]':>9} {'method':<11} {'cost mean':>11} {'± sd':>9} {'Σdelay s':>10} {'E dyn J':>9}"
                 f" {'mean α':>7} {'A8 Fig.7':>9}")
    table = {}
    for B in SIZES:
        cfg = sim.load_config(os.path.join(HERE, f"m7_source_setting_L{B}B{suffix}.json"))
        actor = os.path.join(ROOT, "RESULTS", "M7_source_setting_fig7", f"L{B}B{suffix}", "actor.npz")
        for name, mk in (("DDPG", lambda: A8DDPG(actor, omega=OMEGA)), ("LOCAL", LocalOnly), ("OFFLOADING", NearestAUV)):
            cs, ds, es, al = [], [], [], []
            for s in SEEDS:
                m = mk()
                c, d, e = cost(sim.run(cfg, sim.generate(cfg, s), m))
                cs.append(c); ds.append(d); es.append(e)
                if name == "DDPG":
                    al.append(float(np.mean(np.concatenate(m.alphas))))
            table[(B, name)] = np.mean(cs)
            lines.append(f"{B:>9} {name:<11} {np.mean(cs):>11.1f} {np.std(cs, ddof=1):>9.1f} {np.mean(ds):>10.1f} "
                         f"{np.mean(es):>9.1f} {np.mean(al) if al else float('nan'):>7.3f} {A8_FIG7[B][name]:>9}")
    for name in ("DDPG", "LOCAL", "OFFLOADING"):
        r = [table[(SIZES[i + 1], name)] / table[(SIZES[i], name)] for i in range(2)]
        lines.append(f"growth per decade {name:<11}: x{r[0]:.2f}, x{r[1]:.2f}")
    for B in SIZES:
        lines.append(f"L {B:>7} B: DDPG/LOCAL {table[(B, 'DDPG')] / table[(B, 'LOCAL')]:.3f}, "
                     f"OFFLOADING/LOCAL {table[(B, 'OFFLOADING')] / table[(B, 'LOCAL')]:.3f}")
    lines.append("")


def main():
    lines = [__doc__]
    fig7_table(lines, "", "A. Common accounting (AUV receive energy ON, EVO 0.8 W)")
    # Cause check: cost of a fixed split a for every task, with the AUV receive energy (EVO 0.8 W, which A8 does not
    # count; A8 energy = local CPU + transmit + MEC CPU) on and off. L = 1e5 bytes, seeds 0-4.
    lines.append("\nCause check (L = 1e5 bytes, seeds 0-4): cost of a fixed offload fraction a for every task")
    lines.append(f"{'a':>5} {'cost, AUV receive energy ON':>28} {'cost, OFF (A8 accounting)':>26}")
    best = {}
    for a in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0):
        row = []
        for rx in (True, False):
            cfg = sim.load_config(os.path.join(HERE, "m7_source_setting_L100000B.json"),
                                  {"energy": {"switches": {"receive": rx}}})
            c = np.mean([cost(sim.run(cfg, sim.generate(cfg, s), FixedSplit(a)))[0] for s in range(5)])
            row.append(c)
            if rx not in best or c < best[rx][1]:
                best[rx] = (a, c)
        lines.append(f"{a:>5.1f} {row[0]:>28.1f} {row[1]:>26.1f}")
    lines.append(f"best a with receive ON: {best[True][0]} (cost {best[True][1]:.1f}); "
                 f"with receive OFF: {best[False][0]} (cost {best[False][1]:.1f})")
    lines.append("")
    fig7_table(lines, "_norx", "B. A8 accounting (AUV receive energy OFF); DDPG retrained on it")
    txt = "\n".join(lines)
    os.makedirs(os.path.join(ROOT, "RESULTS", "source_setting_checks"), exist_ok=True)
    with open(os.path.join(ROOT, "RESULTS", "source_setting_checks", "m7_fig7.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
