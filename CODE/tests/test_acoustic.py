"""Tests for CODE/models/acoustic.py (STUDY_PLAN Day 2, 2026-12-03).

Run either way (pytest is not required):
    python3 CODE/tests/test_acoustic.py      # prints a table of every checked value
    python3 -m pytest CODE/tests/test_acoustic.py
Last output saved in CODE/tests/test_acoustic_output.txt.

Kinds of expected values, kept apart on purpose:
  PUBLISHED   value printed in a source: Thorp sanity target (RESEARCH_RULES §4), EVO datasheet cap,
              B1 Fig. 3 read off the figure (NOTES/figure_readings/B1_fig3_readings.md;
              [INFERENCE: figure reading], uncertainty about ±0.5 dB / ±0.2 kHz).
  CALC-DAY1   value printed by CODE/tests/day1_parameter_checks.py and quoted in PARAMETERS.md.
              Same formulas re-implemented, so this is a regression check, NOT validation.
  PROPERTY    behaviour that must hold by construction.
  INFO        printed, not asserted.
HOU (JSAC 2023) prints no numeric SNR or rate (results are profit plots), so the SNR check uses B1.
Random parts use numpy default_rng(seed=20261203), recorded here (RESEARCH_RULES §5).
Revised 2026-12-03 after REVIEWS/REVIEW_2026-12-03 (#10 labels, #13 band width, #16 seed/date).
IMPLEMENTATION = an input echoed back or a source formula on its own inputs; not validation.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from models import acoustic as ac  # noqa: E402

SEED = 20261203
RESULTS = []  # (name, computed, expected, tol, kind)
F_GRID = np.linspace(0.05, 30, 59_901)   # kHz, 0.0005 kHz step, for B1 Fig. 3 curves
B1_FIG3 = dict(k_spread=1.5, shipping=0.5, wind_mps=0.0)  # ASSUMPTION: not stated in B1 for Fig. 3


def check(name, computed, expected, tol, kind):
    RESULTS.append((name, float(computed), expected, tol, kind))
    assert abs(computed - expected) <= tol, f"{name}: {computed:.4g} vs {expected} ± {tol}"


def info(name, value, kind="INFO"):
    RESULTS.append((name, float(value), None, None, kind))


# ================================================================== PUBLISHED
def test_thorp_10khz_published():
    check("Thorp 10 kHz [dB/km]", ac.thorp_db_per_km(10), 1.19, 0.01, "PUBLISHED RESEARCH_RULES §4")


def test_b1_fig3_peak_snr_factor():
    """B1 Fig. 3: max over f of 1/(A N), and where it occurs, for 5/10/50/100 km."""
    readings = {5: (-90.3, 8.7, 0.75), 10: (-98.1, 6.3, 0.75), 50: (-118.3, 2.2, 0.3), 100: (-127.3, 0.9, 0.3)}
    for km, (peak_db, f_pk, f_tol) in readings.items():
        g = ac.inverse_an_db(km * 1e3, F_GRID, **B1_FIG3)
        i = int(np.argmax(g))
        check(f"B1 Fig.3 peak 1/AN, {km} km [dB]", g[i], peak_db, 1.0, "PUBLISHED B1 Fig.3 (read)")
        check(f"B1 Fig.3 peak frequency, {km} km [kHz]", F_GRID[i], f_pk, f_tol, "PUBLISHED B1 Fig.3 (read)")


def test_b1_fig3_band_edges():
    """B1 Fig. 3 arrows: frequencies where 1/(A N) crosses the drawn level."""
    for km, level, lo, hi in ((100, -130.0, 0.45, 2.1), (10, -102.1, 2.1, 10.5)):
        g = ac.inverse_an_db(km * 1e3, F_GRID, **B1_FIG3)
        band = F_GRID[g >= level]
        check(f"B1 Fig.3 band low edge, {km} km [kHz]", band.min(), lo, 0.3, "PUBLISHED B1 Fig.3 (read)")
        check(f"B1 Fig.3 band high edge, {km} km [kHz]", band.max(), hi, 0.3, "PUBLISHED B1 Fig.3 (read)")
        if km == 100:
            # Review #13. B1's own Fig. 3 arrows span 0.45-2.1 kHz = 1.65 kHz, so the text's "about 1 kHz"
            # is B1's rounding (or the capacity-based definition of its ref. [2]), not a gap in our model.
            # Residual vs the figure: +0.09 kHz (+5 %), almost all at the low edge (0.38 vs 0.45 kHz), where
            # the curve is steep and hard to read. k/s/w sensitivity: link_day2_checks.py §6.
            info("100 km band width at -130 dB [kHz] (B1 Fig.3 arrows 1.65; text 'about 1')",
                 band.max() - band.min())


def test_b1_source_level_1w_1m_info():
    """B1 p.88 footnote: 1 W radiated -> 172 dB re µPa at 1 m. With our I_ref (F4) and spherical
    spreading the same case gives 170.75 dB. Not asserted: B1's number is a rounded rule of thumb;
    the 1.25 dB gap is reported, and it does not change any rate (the e·B cap binds, see INFO below)."""
    sl = 10 * math.log10(1 / (4 * math.pi * 1.0 ** 2) / ac.I_REF_W_PER_M2)
    info("SL 1 W, 1 m, spherical, our I_ref [dB re uPa] (B1: 172)", sl, "INFO vs PUBLISHED B1 p.88")


def test_modem_cap_published():
    check("Cap at 16 kHz = EVO input echoed [bit/s]", ac.rate_cap_bps(), 13.9e3, 1e-6, "IMPLEMENTATION")


# ================================================================== CALC-DAY1 regression
def test_thorp_day1_values():
    for f, exp in ((1, 0.069), (20, 4.134), (26, 6.527), (30, 8.280), (204, 51.611)):
        check(f"Thorp {f} kHz [dB/km]", ac.thorp_db_per_km(f), exp, 5e-4, "CALC-DAY1 §1")


def test_noise_day1_values():
    for f, exp in ((10, 29.35), (20, 23.87), (26, 22.06), (30, 21.27)):
        check(f"Noise {f} kHz s0.5 w0 [dB re uPa^2/Hz]", ac.noise_psd_db(f), exp, 5e-3, "CALC-DAY1 §2")


def test_source_level_day1_values():
    for p, exp in ((2.8, 148.2), (8.0, 152.8), (35.0, 159.2)):
        check(f"SL {p} W, eta 0.2, H 200 m [dB re uPa]", ac.source_level_db(p, 0.2, 200), exp, 0.05,
              "CALC-DAY1 §12")


def test_default_link_day1_values():
    for d, snr_exp, sh_exp in ((1000, 32.60, 173.3e3), (2000, 26.12, 138.9e3), (3500, 19.09, 101.8e3)):
        st = ac.link(d)
        check(f"SNR {d} m, EVO tier [dB]", st.snr_db[0], snr_exp, 5e-3, "CALC-DAY1 §12")
        check(f"Shannon {d} m [bit/s]", st.shannon_bps[0], sh_exp, 50, "CALC-DAY1 §12")
        check(f"Rate (capped) {d} m [bit/s]", st.rate_bps[0], 13.9e3, 1e-6, "PROPERTY cap binds")
        assert st.feasible[0]


def test_hou_table2_link_day1_values():
    """HOU Table II link: f 30 kHz, B 10 kHz, P 30 mW, eta 0.2, H 180 m, no cap, no threshold."""
    cfg = ac.LinkConfig(f_khz=30, bandwidth_hz=10e3, depth_m=180, efficiency=None,
                        fixed_p_tx_w=30e-3, snr_min_db=-math.inf)
    for d, snr_exp, r_exp in ((250, 29.68, 98.60e3), (1000, 14.44, 48.47e3), (3000, -9.28, 1.61e3)):
        st = ac.link(d, cfg)
        check(f"HOU-params SNR {d} m [dB]", st.snr_db[0], snr_exp, 5e-3, "CALC-DAY1 §3")
        check(f"HOU-params rate {d} m [bit/s]", st.rate_bps[0], r_exp, 5, "CALC-DAY1 §3")


def test_fixed_10w_day1_value():
    st = ac.link(1000, ac.LinkConfig(fixed_p_tx_w=10.0))
    check("Shannon 10 W, 1 km [bit/s]", st.shannon_bps[0], 202.7e3, 50, "CALC-DAY1 (PARAMETERS C-3)")


def test_cap_scales_with_bandwidth():
    for b, exp in ((2e3, 1.74e3), (10e3, 8.69e3)):
        check(f"Cap B {b/1e3:.0f} kHz [bit/s]", ac.rate_cap_bps(ac.LinkConfig(bandwidth_hz=b)), exp, 5,
              "CALC-DAY1 §12")


# ================================================================== PROPERTY
def test_snr_where_shannon_meets_cap():
    snr_star = 10 * math.log10(2 ** ac.MODEM_EFFICIENCY_BPS_PER_HZ - 1)
    check("Shannon at SNR* = cap [bit/s]", ac.shannon_rate_bps(snr_star, 16e3), 13.9e3, 1e-6, "PROPERTY")
    info("SNR* above which the cap binds [dB]", snr_star)


def test_power_tiers_and_range():
    d = np.array([999, 1000, 1001, 2000, 2001, 3500, 3501])
    p = ac.p_tx_tier_w(d)
    assert list(p[:6]) == [2.8, 2.8, 8.0, 8.0, 35.0, 35.0] and np.isnan(p[6])
    st = ac.link(d)
    assert list(st.feasible) == [True] * 6 + [False]
    assert st.rate_bps[-1] == 0.0 and st.snr_db[-1] == -np.inf


def test_snr_falls_with_distance_inside_a_tier():
    for lo, hi in ((1, 1000), (1001, 2000), (2001, 3500)):
        assert np.all(np.diff(ac.link(np.linspace(lo, hi, 200)).snr_db) < 0)


def test_propagation_delay():
    check("Delay 1500 m [s]", ac.propagation_delay_s(1500)[()], 1.0, 1e-12, "PROPERTY F6")
    check("Upload+prop 3e5 bit, 3500 m [s]", ac.transfer_time_s(3e5, 3500)[0], 23.9, 0.05, "CALC-DAY1 §12")


def test_distance_below_reference_rejected():
    try:
        ac.transmission_loss_db(0.5, 26)
    except ValueError:
        return
    raise AssertionError("d < 1 m must raise")


def test_slant_distance():
    check("Slant (0,0,-180)->(1000,0,-190) [m]", ac.slant_distance_m((0, 0, -180), (1000, 0, -190)),
          math.hypot(1000, 10), 1e-9, "PROPERTY")


# ================================================================== shadowing switch (F7)
def test_switch_off_is_thorp_only_and_rejects_shadow():
    st = ac.link(1500)
    assert np.all(st.shadow_db == 0)
    try:
        ac.link(1500, shadow_db=3.0)
    except ValueError:
        pass
    else:
        raise AssertionError("shadow_db with switch off must raise")


def test_switch_on_needs_rng_and_is_reproducible():
    cfg = ac.LinkConfig(shadowing=True, sigma_shadow_db=2.0)
    try:
        ac.link(1500, cfg)
    except ValueError:
        pass
    else:
        raise AssertionError("switch on without rng must raise")
    d = np.full(100_000, 1500.0)
    a = ac.link(d, cfg, rng=np.random.default_rng(SEED))
    b = ac.link(d, cfg, rng=np.random.default_rng(SEED))
    assert np.array_equal(a.snr_db, b.snr_db)
    base = ac.link(1500).snr_db[0]
    check("Shadowing std of SNR, sigma 2 dB, n 1e5 [dB]", a.snr_db.std(), 2.0, 0.02, "PROPERTY F7")
    check("Shadowing mean SNR shift [dB]", a.snr_db.mean() - base, 0.0, 0.02, "PROPERTY F7")


def test_shadowing_can_break_link_at_threshold():
    """3500 m: SNR 19.09 dB, so X > 9.09 dB drops it below SNR_min 10 dB -> rate 0."""
    cfg = ac.LinkConfig(shadowing=True)
    assert ac.link(3500, cfg, shadow_db=9.0).feasible[0]
    st = ac.link(3500, cfg, shadow_db=9.2)
    assert not st.feasible[0] and st.rate_bps[0] == 0.0


def test_outage_info():
    """Outage at the worst in-range link (3500 m): Monte Carlo vs analytic Gaussian tail."""
    cfg = ac.LinkConfig(shadowing=True, sigma_shadow_db=3.0)
    st = ac.link(np.full(400_000, 3500.0), cfg, rng=np.random.default_rng(SEED))
    margin = ac.link(3500).snr_db[0] - cfg.snr_min_db
    analytic = 0.5 * math.erfc(margin / (3.0 * math.sqrt(2)))
    check("Outage 3500 m, sigma 3 dB (MC vs analytic)", np.mean(~st.feasible), analytic, 3e-4, "PROPERTY F7")
    info("Outage 3500 m, sigma 3 dB, analytic [fraction]", analytic)


# ================================================================== runner
if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\nseed = {SEED}\n{'check':<58}{'computed':>13}{'expected':>11}{'tol':>8}  kind")
    for name, c, e, tol, kind in RESULTS:
        es = "-" if e is None else f"{e:.6g}"
        ts = "-" if tol is None else f"{tol:.2g}"
        print(f"{name:<58}{c:>13.6g}{es:>11}{ts:>8}  {kind}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
