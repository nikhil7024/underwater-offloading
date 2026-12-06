"""Tests for CODE/models/satellite.py (2026-12-03). Run: python3 CODE/tests/test_satellite.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from models import satellite as sat  # noqa: E402


def test_slant_30deg_day1_value():
    """CALC-DAY1 §10 / PARAMETERS B.5: 1369.9 km, 4.57 ms one-way, 9.13 ms round trip at 30 deg."""
    d = sat.slant_range_m()
    assert abs(d / 1e3 - 1369.9) < 0.05, d
    assert abs(d / sat.C_LIGHT_MPS * 1e3 - 4.57) < 0.005
    assert abs(sat.delay_s(hops=2) * 1e3 - 9.13) < 0.005


def test_zenith_is_orbit_height():
    """PROPERTY: at 90 deg elevation the slant range equals h (784 km -> 2.61 ms one-way)."""
    d = sat.slant_range_m(elevation_deg=90.0)
    assert abs(d - sat.LEO_HEIGHT_M) < 1e-3
    assert abs(sat.delay_s(hops=1, elevation_deg=90.0) * 1e3 - 2.61) < 0.005


if __name__ == "__main__":
    for t in (test_slant_30deg_day1_value, test_zenith_is_orbit_height):
        t()
        print("PASS ", t.__name__)
    print(f"slant 30 deg = {sat.slant_range_m()/1e3:.1f} km; 2-hop delay = {sat.delay_s()*1e3:.2f} ms")
    print("2/2 tests passed")
