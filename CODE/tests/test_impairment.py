"""Tests for models/impairment.py and the S6 path of sim/engine.py (added 6 Dec 2026).
Run: python3 -m pytest -q CODE/tests/test_impairment.py
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import sim  # noqa: E402
from models import acoustic as ac  # noqa: E402
from models import impairment as imp  # noqa: E402
from methods import GreedyMinDelay  # noqa: E402

CFG = os.path.join(HERE, "..", "experiments", "default_M.json")


def test_bpsk_textbook_value():
    # sanity value (RESEARCH_RULES §4): uncoded BPSK reaches BER ~1e-5 at Eb/N0 = 9.6 dB
    sinr_db = 9.6 - 10 * math.log10(16e3 / 13.9e3)     # Eb/N0 = SINR * B / R
    ber = imp.ber_bpsk(sinr_db, 13.9e3, 16e3)
    assert 0.9e-5 < ber < 1.1e-5, ber


def test_per_form_and_limits():
    assert imp.per_packet(0.0) == 0.0
    assert imp.per_packet(1.0) == 1.0
    ber = 1e-4
    assert abs(imp.per_packet(ber, 1024) - (1 - (1 - ber) ** 1024)) < 1e-12


def test_sinr_without_interference_equals_snr():
    lc = ac.LinkConfig()
    for d, p in ((800.0, 2.8), (1800.0, 8.0), (3400.0, 35.0)):
        s = imp.received_level_db(p, d, lc)
        assert abs(imp.sinr_db(s, [], imp.noise_band_db(lc)) - float(ac.snr_db(d, p, lc))) < 1e-9


def test_retransmission_mean():
    rng = np.random.default_rng(1)
    n, per = 200, 0.3
    draws = [imp.transmissions_needed(n, per, rng) for _ in range(4000)]
    assert abs(np.mean(draws) - n / (1 - per)) < 0.01 * n / (1 - per)
    assert imp.transmissions_needed(n, 0.0, rng) == n
    assert imp.transmissions_needed(n, 1.0, rng) == math.inf


def test_common_random_numbers():
    a = imp.stream(1000, 6, 1, 3, 10002, 4).normal()
    b = imp.stream(1000, 6, 1, 3, 10002, 4).normal()
    c = imp.stream(1000, 6, 1, 3, 10002, 5).normal()
    assert a == b and a != c


def test_ideal_link_unchanged():
    cfg = sim.load_config(CFG)
    assert cfg["_config_hash"] == "7187b3d947c0"        # the S1 config hash before S6 existed
    s = sim.run(cfg, sim.generate(cfg, 1000), GreedyMinDelay()).summary()
    assert abs(s["success_rate"] - 0.9794871794871794) < 1e-12 and "link" not in s


def test_impaired_run_is_reproducible_and_logs_links():
    cfg = sim.load_config(CFG, overrides={"impairment": {"shadowing": True, "interference": True, "gain_db": 0.0}})
    a = sim.run(cfg, sim.generate(cfg, 0), GreedyMinDelay()).summary()
    b = sim.run(cfg, sim.generate(cfg, 0), GreedyMinDelay()).summary()
    assert a == {**b, "decide_s_mean": a["decide_s_mean"], "decide_s_max": a["decide_s_max"]}
    assert a["link"]["n_tx_stages"] > 0


def test_local_only_untouched_by_impairment():
    from methods import LocalOnly
    c0 = sim.load_config(CFG)
    c3 = sim.load_config(CFG, overrides={"impairment": {"shadowing": True, "interference": True}})
    s0 = sim.run(c0, sim.generate(c0, 0), LocalOnly()).summary()
    s3 = sim.run(c3, sim.generate(c3, 0), LocalOnly()).summary()
    assert s0["success_rate"] == s3["success_rate"] and abs(s0["total_energy_j"] - s3["total_energy_j"]) < 1e-9


# ---- review 2 N1 (6 Dec): ARQ retry limit -------------------------------------------------------------------------
def test_limited_edge_cases():
    rng = imp.stream(1, 2)
    assert imp.transmissions_limited(0, 0.5, 3, rng) == (0, False)
    assert imp.transmissions_limited(10, 0.0, 3, rng) == (10, False)
    assert imp.transmissions_limited(10, 1.0, 3, rng) == (4, True)      # first packet fails all 1 + 3 tries
    assert imp.transmissions_limited(10, 1.0, 0, rng) == (1, True)


def test_limited_matches_unlimited_when_limit_is_never_hit():
    # PER 0.2, R = 30: P(a packet fails 31 times) ~ 2e-22, so the mean airtime factor must be 1/(1-PER) = 1.25
    rng = imp.stream(3, 4)
    fac = [imp.transmissions_limited(200, 0.2, 30, rng)[0] / 200 for _ in range(400)]
    assert abs(np.mean(fac) - 1.25) < 0.01


def test_limited_give_up_probability():
    # PER 0.5, R = 1, 1 packet: give up with probability 0.25; tries are 1 (p .5), 2 (p .25), or 2 and gave up
    rng = imp.stream(5, 6)
    out = [imp.transmissions_limited(1, 0.5, 1, rng) for _ in range(20000)]
    gave = np.mean([g for _, g in out])
    assert abs(gave - 0.25) < 0.01
    assert all(n <= 2 for n, _ in out)
