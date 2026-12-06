"""Tests for CODE/models/energy.py (STUDY_PLAN Day 2, 2026-12-03; revised after REVIEWS/REVIEW_2026-12-03).

Run:  python3 CODE/tests/test_energy.py     (or python3 -m pytest CODE/tests/test_energy.py)
Last output saved in CODE/tests/test_energy_output.txt. No randomness.

Kinds (review #10 – kept strictly apart):
  VALIDATION      model output compared with an independent number the model was NOT built from.
                  Reported as VALIDATION ERROR where it does not match (not asserted).
  DATASET         reproduces a value stored in MSMU-UAV-CO (independent of our inputs except the formula).
  IMPLEMENTATION  a source's own formula applied to the same source's own inputs (or an input echoed back).
                  Shows the code is typed correctly; it is NOT validation.
  HAND            hand calculation written out with literal numbers and units.
  CALC-DAY1       regression against day1_parameter_checks.py (same formulas; not validation).
  INFO            printed, not asserted.
Missing data -> SKIP (never PASS).
"""
import collections
import csv
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from models import energy as en  # noqa: E402

MSMU_CSV = os.path.join(HERE, "..", "..", "DATA", "raw", "MSMU-UAV-CO", "data", "subtask_table.csv")
RESULTS = []


class Skip(Exception):
    pass


def skip(msg):
    try:
        import pytest
    except ImportError:
        raise Skip(msg)
    pytest.skip(msg)


def check(name, computed, expected, tol, kind):
    RESULTS.append((name, float(computed), expected, tol, kind))
    assert abs(computed - expected) <= tol, f"{name}: {computed:.6g} vs {expected} ± {tol}"


def info(name, value, kind="INFO"):
    RESULTS.append((name, float(value), None, None, kind))


# ================================================================== VALIDATION (out-of-sample)
def test_validation_other_vehicles():
    """MARES model vs vehicles it was not fitted to. Reported, not asserted (review #10).
    REMUS 100 datasheet: 1.5 kWh over ~10 h, 67 km in 10 h = 1.86 m/s -> ~150 W average [VERIFIED: REMUS].
    Tethys: ~12 W propulsion at 0.96 m/s [VERIFIED: BEL §III.C]."""
    p_remus = en.move_power_w(1.86, 0.0, en.MARES)
    info("REMUS 100: MARES model at 1.86 m/s [W] (datasheet ~150 W)", p_remus, "VALIDATION")
    info("REMUS 100: relative error [%]", (p_remus / 150.0 - 1) * 100, "VALIDATION ERROR")
    p_teth = en.move_power_w(0.96, 0.0, en.MARES, en.EnergySwitches(hotel=False))
    info("Tethys: MARES drag only at 0.96 m/s [W] (measured ~12 W)", p_teth, "VALIDATION")
    info("Tethys: relative error [%]", (p_teth / 12.0 - 1) * 100, "VALIDATION ERROR")
    info("MARES cubic model at 6 m/s [W] (D8 Table 3: 42 W)", en.move_power_w(6.0, 0.0, en.MARES), "INFO")


# ================================================================== DATASET: compute and radio energy
def _msmu_users():
    if not os.path.exists(MSMU_CSV):
        skip("MSMU subtask_table.csv not found")
    users = collections.defaultdict(list)
    with open(MSMU_CSV, newline="") as f:
        for r in csv.DictReader(f):
            users[(r["scenario_id"], r["user_id"])].append(r)
    return users


def test_msmu_local_compute_energy():
    """MSMU E_swarm for users whose oracle plan runs all 3 subtasks locally = sum kappa f_local^2 C (F9 form)."""
    rel = []
    for rows in _msmu_users().values():
        if all(r["oracle_offload_label_swarm"] == "0" for r in rows):
            e = sum(en.compute_energy_j(float(r["subtask_cpu_cycles"]), float(r["local_cpu_freq"]),
                                        float(r["kappa"])) for r in rows)
            rel.append(e / float(rows[0]["E_swarm"]) - 1)
    info("MSMU all-local users checked [count]", len(rel), "DATASET")
    check("MSMU local compute energy, max |rel. error|", np.max(np.abs(rel)), 0.0, 1e-5, "DATASET MSMU E_swarm")


def test_msmu_transmit_energy():
    """MSMU E_swarm for all-offload users = sum P_tx (Z/R + 0.2 s setup) [MSMU README; PROVENANCE OVERHEAD_S]."""
    rel = []
    for rows in _msmu_users().values():
        if all(r["oracle_offload_label_swarm"] == "1" for r in rows):
            e = sum(en.radio_energy_j(float(r["subtask_data_size"]), float(r["oracle_ref_rate_swarm"]),
                                      float(r["P_tx"]), t_overhead_s=0.2) for r in rows)
            rel.append(e / float(rows[0]["E_swarm"]) - 1)
    info("MSMU all-offload users checked [count]", len(rel), "DATASET")
    check("MSMU transmit energy, max |rel. error|", np.max(np.abs(rel)), 0.0, 1e-5, "DATASET MSMU E_swarm")


# ================================================================== IMPLEMENTATION (circular by design)
def test_impl_cruz_optimal_speed():
    """CRUZ Eq. (6) on CRUZ Table I inputs -> CRUZ's 0.66 m/s. Checks the code, not the physics."""
    check("MARES optimal speed [m/s] (CRUZ 0.66)", en.optimal_speed_mps(en.MARES), 0.66, 0.01, "IMPLEMENTATION")


def test_impl_cruz_endurance():
    """CRUZ inputs (E_t 2.16e6 J) -> CRUZ's '>26 h'."""
    h = en.endurance_h(2.16e6, 0.66, en.MARES)
    info("MARES endurance at 0.66 m/s [h] (CRUZ: >26 h)", h, "IMPLEMENTATION")
    assert h > 26.0


def test_impl_hover_and_d8():
    """Still-water hover = hotel input (15 W, also D8's P_ah); D8 7 J/m = D8's own 42 W / 6 m/s."""
    check("Hover power, still water = p_hotel input [W]", en.hover_power_w(0.0, en.MARES), 15.0, 1e-12,
          "IMPLEMENTATION")
    check("D8 constant model, energy per metre at 6 m/s [J/m]", en.energy_per_metre_j(6.0, en.D8_CONST),
          7.0, 1e-12, "IMPLEMENTATION")


# ================================================================== HAND calculations (units)
def test_hand_node_mcu_energy():
    """F9b. P = I·V: 0.048 A * 3.3 V = 0.1584 W (60 MHz, peripherals on); 0.190 A * 3.3 V = 0.627 W (216 MHz).
    Default task: 2e5 bit * 1e4 cycle/bit = 2e9 cycle.
    60 MHz:  t = 2e9/60e6 = 33.333 s; E = 0.1584 W * 33.333 s = 5.280 J   [W·s = J]
    216 MHz: t = 2e9/216e6 = 9.2593 s; E = 0.627 W * 9.2593 s = 5.8056 J
    old kappa form: 1e-28 * (60e6)^2 * 2e9 = 7.2e-4 J -> ratio 5.280/7.2e-4 = 7333 (review #6)"""
    m = en.EnergyModel()
    check("MCU run power 60 MHz [W]", en.mcu_run_power_w(60e6), 0.1584, 1e-12, "HAND")
    check("Node compute 2e9 cycles, 60 MHz [J]", m.local_compute(2e9, 60e6), 5.280, 1e-9, "HAND")
    check("Node compute 2e9 cycles, 216 MHz [J]", m.local_compute(2e9, 216e6), 5.8056, 1e-3, "HAND")
    mk = en.EnergyModel(en.EnergyConfig(node_cpu_model="kappa"))
    check("Node compute, old kappa form, 60 MHz [J]", mk.local_compute(2e9, 60e6), 7.2e-4, 1e-15, "HAND")
    info("MCU / kappa node energy ratio, 60 MHz", m.local_compute(2e9, 60e6) / mk.local_compute(2e9, 60e6))
    try:
        m.local_compute(2e9, 600e6)
    except ValueError:
        pass
    else:
        raise AssertionError("600 MHz has no datasheet power and must raise")


def test_node_energy_break_even_info():
    """Offloading saves node energy only if c_b * e_cyc > P_tx / R (per bit). 2.8 W / 13 900 bit/s = 2.0144e-4 J/bit."""
    e_tx_bit = 2.8 / 13900
    for f, per in ((60e6, "enabled"), (60e6, "disabled"), (216e6, "enabled")):
        e_cyc = en.mcu_run_power_w(f, per) / f
        info(f"Break-even c_b, {f/1e6:.0f} MHz, peripherals {per} [cycles/bit]", e_tx_bit / e_cyc)


def test_hand_listen_energy():
    """5 mW * 300 s = 1.5 J; 285 mW * 300 s = 85.5 J (EVO listen range, one horizon)."""
    check("Listen energy 5 mW, 300 s [J]", en.EnergyModel().listen(300.0), 1.5, 1e-12, "HAND")
    m = en.EnergyModel(en.EnergyConfig(p_listen_w=0.285))
    check("Listen energy 285 mW, 300 s [J]", m.listen(300.0), 85.5, 1e-9, "HAND")


def test_hand_server_compute_energy():
    """kappa [J s^2/cycle^3] * f^2 [cycle^2/s^2] * C [cycle] = J.
    C = 2e5 bit * 1750 cycle/bit = 3.5e8 cycle; f = 1e9 cycle/s.
    kappa 1e-28: 1e-28 * 1e18 * 3.5e8 = 3.5e-2 J;  kappa 1.25e-26: 4.375 J;  time 0.35 s"""
    check("Compute energy, kappa 1e-28 [J]", en.compute_energy_j(3.5e8, 1e9, 1e-28), 3.5e-2, 1e-12, "HAND")
    check("Compute energy, kappa 1.25e-26 [J]", en.compute_energy_j(3.5e8, 1e9, 1.25e-26), 4.375, 1e-9, "HAND")
    check("Compute time [s]", en.compute_time_s(3.5e8, 1e9), 0.35, 1e-12, "HAND")


def test_hand_radio_energy():
    """W * (bit / (bit/s)) = J.  2e5 bit at 13 900 bit/s = 14.388 s.
    transmit 2.8 W * 14.388 s = 40.288 J;  receive 0.8 W * 14.388 s = 11.511 J"""
    check("Airtime 2e5 bit at 13.9 kbit/s [s]", 2e5 / 13900.0, 14.388, 1e-3, "HAND")
    check("Transmit energy 2.8 W [J]", en.radio_energy_j(2e5, 13900, 2.8), 40.288, 1e-3, "HAND")
    check("Receive energy 0.8 W [J]", en.EnergyModel().receive(2e5, 13900), 11.511, 1e-3, "HAND")


def test_hand_propulsion_power():
    """(K/eta) [kg/m] * v^3 [m^3/s^3] = W.  K/eta = 4/0.15 = 26.667 kg/m.
    0.66^3 = 0.287496 -> 7.666 W + 15 W = 22.666 W;  1.5^3 = 3.375 -> 90 W + 15 W = 105 W;
    22.666 W / 0.66 m/s = 34.343 J/m"""
    check("MARES power at 0.66 m/s [W]", en.move_power_w(0.66, 0.0, en.MARES), 22.666, 1e-3, "HAND")
    check("MARES power at 1.5 m/s [W]", en.move_power_w(1.5, 0.0, en.MARES), 105.0, 1e-9, "HAND")
    check("MARES energy per metre at 0.66 m/s [J/m]", en.energy_per_metre_j(0.66, en.MARES), 34.343, 1e-3, "HAND")


def test_hand_auv_energy_period():
    """Move 10 s at 0.66 m/s + hover 5 s, still water: 22.666*10 + 15*5 = 301.66 J"""
    check("AUV energy, 10 s move + 5 s hover [J]", en.auv_energy_j(10, 0.66, 5, 0.0, en.MARES), 301.66, 1e-2, "HAND")


def test_hand_relative_velocity():
    """HOU Eq. (48): 1 m/s east, current 0.5 m/s north -> sqrt(1.25) = 1.1180 m/s; head current -> 1.5 m/s."""
    check("Relative speed [m/s]", en.relative_speed_mps([1.0, 0.0], [0.0, 0.5]), 1.1180, 1e-4, "HAND")
    check("Relative speed, head current [m/s]", en.relative_speed_mps(1.0, -0.5), 1.5, 1e-12, "HAND")


# ================================================================== CALC-DAY1 regression (HOU constants)
def test_hou_low_case_day1_values():
    no_hotel = en.EnergySwitches(hotel=False)
    knot = 1852 / 3600
    check("HOU drag power at 3 kn [W]", en.move_power_w(3 * knot, 0.0, en.HOU_LOW, no_hotel), 8.61, 5e-3, "CALC-DAY1 §4")
    check("HOU hover drag vs 0.5 m/s current [W]", en.hover_power_w(0.5, en.HOU_LOW, no_hotel), 0.293, 5e-4, "CALC-DAY1 §4")
    check("HOU K/eta [kg/m]", en.HOU_LOW.k_over_eta, 2.34, 5e-3, "CALC-DAY1 §11")


# ================================================================== switches (S5)
def test_each_switch_zeroes_only_its_component():
    def all_terms(m):
        return dict(loc=m.local_compute(2e9, 60e6), srv=m.server_compute(3.5e8, 1.5e9),
                    tx=m.transmit(2e5, 13900, 2.8), rx=m.receive(2e5, 13900), ls=m.listen(300.0))
    full = all_terms(en.EnergyModel())
    for sw_name, key in (("compute_local", "loc"), ("compute_server", "srv"), ("transmit", "tx"),
                         ("receive", "rx"), ("listen", "ls")):
        got = all_terms(en.EnergyModel(en.EnergyConfig(switches=en.EnergySwitches(**{sw_name: False}))))
        for k, val in got.items():
            assert (val == 0.0) if k == key else (val == full[k]), (sw_name, k)
    v, vc, s = 0.66, 0.5, en.EnergySwitches
    mv, hv = en.move_power_w(v, vc, en.MARES), en.hover_power_w(vc, en.MARES)
    assert en.move_power_w(v, vc, en.MARES, s(propulsion=False)) == en.MARES.p_hotel_w
    assert math.isclose(en.move_power_w(v, vc, en.MARES, s(hotel=False)), mv - en.MARES.p_hotel_w)
    assert en.hover_power_w(vc, en.MARES, s(hover=False)) == en.MARES.p_hotel_w
    assert math.isclose(en.hover_power_w(vc, en.MARES, s(hotel=False)), hv - en.MARES.p_hotel_w)
    m0 = en.EnergyModel(en.EnergyConfig(switches=en.EnergySwitches.no_auv_motion()))
    assert m0.auv(10, v, 5, vc) == 0.0 and m0.local_compute(2e9, 60e6) == full["loc"]


def test_constant_model_switches():
    assert en.move_power_w(6.0, 0.0, en.D8_CONST, en.EnergySwitches(propulsion=False)) == 0.0
    assert en.hover_power_w(0.0, en.D8_CONST, en.EnergySwitches(hover=False)) == 0.0


def test_size_of_terms_info():
    m = en.EnergyModel()
    info("AUV hover energy per 15 s slot [J]", m.auv(0, 0.0, 15.0))
    info("Transmit energy, 2e5-bit task at 2.8 W [J]", m.transmit(2e5, 13900, 2.8))
    info("Node compute, default task 2e9 cycles at 60 MHz [J]", m.local_compute(2e9, 60e6))


# ================================================================== runner
if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = skipped = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Skip as e:
            skipped += 1
            print(f"SKIP  {t.__name__}: {e}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{'check':<62}{'computed':>13}{'expected':>11}{'tol':>8}  kind")
    for name, c, e, tol, kind in RESULTS:
        es = "-" if e is None else f"{e:.6g}"
        ts = "-" if tol is None else f"{tol:.2g}"
        print(f"{name:<62}{c:>13.6g}{es:>11}{ts:>8}  {kind}")
    print(f"\n{len(tests) - failed - skipped} passed, {skipped} skipped, {failed} failed (of {len(tests)})")
    sys.exit(1 if failed else 0)
