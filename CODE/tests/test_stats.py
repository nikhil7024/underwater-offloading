"""Review 3 Dec #10: the paired Wilcoxon signed-rank test (EXPERIMENTS.md §4) is checked against brute force.
Exact two-sided p = share of the 2^n sign patterns whose W (sum of positive ranks) is at least as extreme as the
observed one. Also checks Holm's step-down correction on a hand example."""
import itertools

import numpy as np
from scipy.stats import rankdata, wilcoxon


def exact_p(d):
    d = np.asarray(d, float)
    r = rankdata(np.abs(d))
    w_obs = r[d > 0].sum()
    mean = r.sum() / 2
    n_ext = sum(1 for s in itertools.product((0, 1), repeat=len(d))
                if abs(np.dot(s, r) - mean) >= abs(w_obs - mean) - 1e-12)
    return n_ext / 2 ** len(d), min(w_obs, r.sum() - w_obs)


def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def test_wilcoxon_exact():
    d = [6, 8, 14, 16, 23, 24, 28, 29, 41, -48, 49, 56, 60, -67, 75]   # no ties, no zeros, n = 15
    p_bf, w_bf = exact_p(d)
    r = wilcoxon(d, method="exact")
    assert r.statistic == w_bf and abs(r.pvalue - p_bf) < 1e-12, (r, p_bf, w_bf)
    print(f"n=15: W = {w_bf:.0f}, exact p brute force {p_bf:.10f}, scipy {r.pvalue:.10f}")
    rng = np.random.default_rng(0)                                      # n = 20 = number of evaluation seeds
    d20 = rng.normal(0.3, 1.0, 20)
    p_bf, w_bf = exact_p(d20)
    r = wilcoxon(d20, method="exact")
    assert r.statistic == w_bf and abs(r.pvalue - p_bf) < 1e-12, (r, p_bf)
    print(f"n=20: W = {w_bf:.0f}, exact p brute force {p_bf:.10f}, scipy {r.pvalue:.10f}")


def test_holm():
    adj = holm([0.01, 0.04, 0.03, 0.005])       # hand: sorted .005*4=.02, .01*3=.03, .03*2=.06, .04*1 -> max(.06,.04)=.06
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02]), adj
    print("Holm adjusted:", adj)


if __name__ == "__main__":
    test_wilcoxon_exact(); test_holm(); print("2/2 tests passed")
