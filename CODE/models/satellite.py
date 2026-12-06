"""Buoy -> LEO satellite link geometry and delay (STUDY_PLAN §4, written 2026-12-03 for CODE/sim).

Moved here from day1_parameter_checks.py §10 so that the simulator does not re-implement it.
Sources (PARAMETERS.md B.5):
  slant range   phi = acos(Re/(Re+h) cos(theta)) - theta ;  d = sqrt(Re^2 + (Re+h)^2 - 2 Re (Re+h) cos(phi))
                [A13 Eqs. (10)-(11), p.14504; A9 Eq. (7), p.13051]
  delay         t = d / c, c = 3e8 m/s [A13 Table I]
  defaults      h = 784 km, theta = 30 deg [A13 Table I]; Re = 6371.0 km [GRS80 mean radius R1]
  rate          R_sat = 0.1 Mbit/s [ROSTE Table 2]
Units: m, deg, s, bit/s.
"""
from __future__ import annotations

import math

R_EARTH_M = 6371.0e3     # PARAMETERS B.5 (GRS80 R1 = 6 371 008.7714 m, rounded as in PARAMETERS)
LEO_HEIGHT_M = 784e3     # A13 Table I
ELEVATION_DEG = 30.0     # A13 Table I; worst (longest) geometry
C_LIGHT_MPS = 3e8        # A13 Table I
RATE_BPS = 1e5           # ROSTE Table 2 (gross 100 kbit/s)


def slant_range_m(h_m=LEO_HEIGHT_M, elevation_deg=ELEVATION_DEG, re_m=R_EARTH_M):
    """A13 Eqs. (10)-(11) / A9 Eq. (7)."""
    th = math.radians(elevation_deg)
    phi = math.acos(re_m / (re_m + h_m) * math.cos(th)) - th
    return math.sqrt(re_m ** 2 + (re_m + h_m) ** 2 - 2 * re_m * (re_m + h_m) * math.cos(phi))


def delay_s(hops=2, h_m=LEO_HEIGHT_M, elevation_deg=ELEVATION_DEG, re_m=R_EARTH_M):
    """Propagation delay over `hops` buoy<->LEO legs. hops = 2 (buoy -> LEO -> ground, bent pipe) is the
    round trip 2d/c that A10 uses (Eq. (22), p.22819) [ASSUMPTION: same geometry on both legs]."""
    return hops * slant_range_m(h_m, elevation_deg, re_m) / C_LIGHT_MPS
