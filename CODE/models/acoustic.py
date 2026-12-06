"""Acoustic link model for the study simulator (STUDY_PLAN §4, Day 2, written 2026-12-03).

Implements PARAMETERS.md §A formulas F1-F7 and the B.1 / B.2 rows. Every formula and default value
points to its PARAMETERS.md row, which holds the source.

Units:
  distance d ............ m       (spreading uses m, absorption uses km = d/1000; PARAMETERS F2 ASSUMPTION)
  carrier frequency ..... kHz     (Thorp and noise formulas are written for kHz)
  bandwidth B ........... Hz
  power ................. W (electrical)
  levels, SNR, losses ... dB
  rate .................. bit/s
  delay ................. s

Scope (STUDY_PLAN §7/§8): LOS only (F5 ASSUMPTION), no multipath/NLOS, no MAC, no trace-calibrated
(ASUNA) channel. Shadowing is the plain log-normal term of F7, OFF unless cfg.shadowing is True.

Pipeline for one link of length d:
  P_tx tier (EVO) -> source level SL (F4) -> transmission loss TL (F1, F2) [+ shadowing X (F7)]
  -> noise N(f)·B (F3) -> SNR (F5) -> Shannon rate (F5) -> min(Shannon, e·B) (Q1 cap)
  -> feasible if d <= d_max and SNR >= SNR_min (M8); rate is 0 when infeasible.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# 1 µPa reference intensity, W/m^2 (PARAMETERS F4; A8 Eqs. (8)-(9))
I_REF_W_PER_M2 = 0.67e-18

# Modem spectral efficiency e = 13.9 kbit/s / 16 kHz (PARAMETERS B.1 "Modem rate cap", Q1).
# Kept unrounded (0.86875); PARAMETERS prints it rounded as 0.869.
MODEM_EFFICIENCY_BPS_PER_HZ = 13.9e3 / 16e3


@dataclass(frozen=True)
class LinkConfig:
    """Defaults = PARAMETERS.md B.1 / B.2 bold values. Change a field to run a sensitivity case."""
    f_khz: float = 26.0            # B.1 Carrier frequency
    bandwidth_hz: float = 16e3     # B.1 Bandwidth
    k_spread: float = 1.5          # B.1 Spreading factor
    shipping: float = 0.5          # B.1 Shipping activity s
    wind_mps: float = 0.0          # B.1 Wind speed w
    c_sound_mps: float = 1500.0    # B.1 Speed of sound
    eta: float = 0.2               # B.1 Circuit efficiency
    depth_m: float = 200.0         # B.1 Water depth H (enters F4 only)
    efficiency: float | None = MODEM_EFFICIENCY_BPS_PER_HZ  # B.1 Modem rate cap; None = no cap
    d_max_m: float = 3500.0        # B.1 Link feasibility
    snr_min_db: float = 10.0       # B.1 Link feasibility (M8); sensitivity 0 dB
    shadowing: bool = False        # B.2 switch: False = Thorp only (default); True for S6
    sigma_shadow_db: float = 2.0   # B.2 Shadowing std. dev. (used only if shadowing is True)
    fixed_p_tx_w: float | None = None  # None = EVO range tiers; a number = one fixed power (e.g. 10 W check)


# ---------------------------------------------------------------- F1 Thorp absorption
def thorp_db_per_km(f_khz):
    """F1: 10 log10 a(f) in dB/km, f in kHz. [HOU Eq. (12); A10 Eq. (10); D1 App.]"""
    f2 = np.asarray(f_khz, dtype=float) ** 2
    return 0.11 * f2 / (1 + f2) + 44 * f2 / (4100 + f2) + 2.75e-4 * f2 + 0.003


# ---------------------------------------------------------------- F2 transmission loss
def transmission_loss_db(d_m, f_khz, k_spread=1.5):
    """F2: TL = 10 log10 A = 10 k log10(d[m]) + a_dB(f) * d[km]. [B1 Eq. (1); HOU Eq. (11)]
    Reference distance l_r = 1 m, so d must be >= 1 m (below that the spreading term is negative)."""
    d = np.asarray(d_m, dtype=float)
    if np.any(d < 1.0):
        raise ValueError("distance must be >= 1 m (reference distance of F2)")
    return 10 * k_spread * np.log10(d) + thorp_db_per_km(f_khz) * d / 1000.0


# ---------------------------------------------------------------- F3 ambient noise
def noise_components_db(f_khz, shipping=0.5, wind_mps=0.0):
    """F3 terms in dB re 1 µPa^2/Hz: turbulence, shipping, wind, thermal. [HOU Eqs. (1)-(4)]"""
    f = np.asarray(f_khz, dtype=float)
    lg = np.log10
    n_t = 17 - 30 * lg(f)
    n_s = 40 + 20 * (shipping - 0.5) + 26 * lg(f) - 60 * lg(f + 0.03)
    n_w = 50 + 7.5 * math.sqrt(wind_mps) + 20 * lg(f) - 40 * lg(f + 0.4)
    n_th = -15 + 20 * lg(f)
    return n_t, n_s, n_w, n_th


def noise_psd_db(f_khz, shipping=0.5, wind_mps=0.0):
    """F3 total: linear sum of the four p.s.d. terms, in dB re 1 µPa^2/Hz. [HOU Eq. (5)]"""
    parts = noise_components_db(f_khz, shipping, wind_mps)
    return 10 * np.log10(sum(10 ** (p / 10) for p in parts))


def inverse_an_db(d_m, f_khz, k_spread=1.5, shipping=0.5, wind_mps=0.0):
    """10 log10[1 / (A(l,f) N(f))] in dB: the distance/frequency factor of the narrowband SNR,
    SNR = S_l(f) / (A N) [B1 Eq. (2)]. This is the quantity plotted in B1 Fig. 3."""
    return -(transmission_loss_db(d_m, f_khz, k_spread) + noise_psd_db(f_khz, shipping, wind_mps))


# ---------------------------------------------------------------- F4 source level
def source_level_db(p_tx_w, eta=0.2, depth_m=200.0):
    """F4: I_T = eta P / (2 pi H); SL = 10 log10(I_T / 0.67e-18) in dB re 1 µPa. [A8 Eqs. (8)-(9)]"""
    i_t = eta * np.asarray(p_tx_w, dtype=float) / (2 * math.pi * depth_m)
    return 10 * np.log10(i_t / I_REF_W_PER_M2)


# ---------------------------------------------------------------- transmit power tiers
def p_tx_tier_w(d_m):
    """EVO S2C R 18/34 power for the range: 2.8 W <= 1 km, 8 W <= 2 km, 35 W <= 3.5 km, NaN beyond.
    [PARAMETERS B.1 Transmit power; EVO, Power - Transmit Mode]"""
    d = np.asarray(d_m, dtype=float)
    return np.select([d <= 1000, d <= 2000, d <= 3500], [2.8, 8.0, 35.0], default=np.nan)


# ---------------------------------------------------------------- F5 SNR and rate
def snr_db(d_m, p_tx_w, cfg: LinkConfig = LinkConfig(), shadow_db=0.0):
    """F5 (LOS): SNR = SL - TL - X - (N + 10 log10 B). shadow_db = X from F7 (positive = extra loss)."""
    tl = transmission_loss_db(d_m, cfg.f_khz, cfg.k_spread)
    n_band = noise_psd_db(cfg.f_khz, cfg.shipping, cfg.wind_mps) + 10 * math.log10(cfg.bandwidth_hz)
    return source_level_db(p_tx_w, cfg.eta, cfg.depth_m) - tl - np.asarray(shadow_db, float) - n_band


def shannon_rate_bps(snr_db_value, bandwidth_hz):
    """F5: R = B log2(1 + SNR). [HOU Eq. (15); B1 Eq. (2) gives the SNR]"""
    return bandwidth_hz * np.log2(1 + 10 ** (np.asarray(snr_db_value, float) / 10))


def rate_cap_bps(cfg: LinkConfig = LinkConfig()):
    """Q1 cap e·B (inf if cfg.efficiency is None)."""
    return math.inf if cfg.efficiency is None else cfg.efficiency * cfg.bandwidth_hz


# ---------------------------------------------------------------- F6 propagation delay
def propagation_delay_s(d_m, c_sound_mps=1500.0):
    """F6: t = d / c. [A8 Eq. (22); c from B1]"""
    return np.asarray(d_m, dtype=float) / c_sound_mps


# ---------------------------------------------------------------- F7 shadowing draw
def draw_shadowing_db(rng: np.random.Generator, sigma_db, size=None):
    """F7: X ~ N(0, sigma^2) dB [B10 §3, Eq. (1)]; one draw per link per slot (B.2 Draw ASSUMPTION).
    The caller owns the seeded generator (RESEARCH_RULES §5)."""
    if sigma_db == 0:
        return np.zeros(size) if size is not None else 0.0
    return rng.normal(0.0, sigma_db, size)


# ---------------------------------------------------------------- one-call link evaluation
@dataclass
class LinkState:
    d_m: np.ndarray
    p_tx_w: np.ndarray
    shadow_db: np.ndarray     # X actually applied (all 0 when the switch is off)
    snr_db: np.ndarray
    shannon_bps: np.ndarray
    rate_bps: np.ndarray      # min(Shannon, e·B), 0 where infeasible
    feasible: np.ndarray      # d <= d_max and SNR >= SNR_min
    delay_prop_s: np.ndarray


def link(d_m, cfg: LinkConfig = LinkConfig(), rng: np.random.Generator | None = None,
         shadow_db=None) -> LinkState:
    """Evaluate links of length d_m (scalar or array).

    Shadowing switch (cfg.shadowing):
      False -> no shadowing; passing shadow_db raises (avoids silently mixing the two cases).
      True  -> X is shadow_db if given (pre-drawn, e.g. shared between methods in one slot),
               otherwise drawn here from rng with sigma = cfg.sigma_shadow_db (rng is then required).
    Links beyond d_max get p_tx NaN, SNR -inf, rate 0, feasible False."""
    d = np.atleast_1d(np.asarray(d_m, dtype=float))
    if not cfg.shadowing:
        if shadow_db is not None:
            raise ValueError("shadow_db given but cfg.shadowing is False")
        x = np.zeros_like(d)
    elif shadow_db is not None:
        x = np.broadcast_to(np.asarray(shadow_db, float), d.shape).copy()
    else:
        if rng is None:
            raise ValueError("cfg.shadowing is True: pass a seeded rng or pre-drawn shadow_db")
        x = np.asarray(draw_shadowing_db(rng, cfg.sigma_shadow_db, d.shape), float)

    in_range = d <= cfg.d_max_m
    p = np.full_like(d, cfg.fixed_p_tx_w) if cfg.fixed_p_tx_w is not None else p_tx_tier_w(d)
    p = np.where(in_range, p, np.nan)
    snr = np.full_like(d, -np.inf)
    snr[in_range] = snr_db(d[in_range], p[in_range], cfg, x[in_range])
    shannon = np.where(in_range, shannon_rate_bps(np.where(in_range, snr, 0.0), cfg.bandwidth_hz), 0.0)
    feasible = in_range & (snr >= cfg.snr_min_db)
    rate = np.where(feasible, np.minimum(shannon, rate_cap_bps(cfg)), 0.0)
    return LinkState(d, p, x, snr, shannon, rate, feasible, propagation_delay_s(d, cfg.c_sound_mps))


def slant_distance_m(p1, p2):
    """3-D Euclidean distance between (x, y, z) points in m. Arrays of shape (..., 3) allowed."""
    return np.linalg.norm(np.asarray(p1, float) - np.asarray(p2, float), axis=-1)


def airtime_s(z_bits, rate_bps):
    """Time a link is busy sending Z bits at rate R: Z / R  [bit / (bit/s) = s] (F10 airtime; added 3 Dec for sim)."""
    return np.asarray(z_bits, float) / np.asarray(rate_bps, float)


def transfer_time_s(z_bits, d_m, cfg: LinkConfig = LinkConfig(), rng=None, shadow_db=None):
    """Upload time = Z/R + d/c (F5 rate + F6 delay). inf if the link is infeasible."""
    st = link(d_m, cfg, rng, shadow_db)
    with np.errstate(divide="ignore"):
        return np.where(st.feasible, np.asarray(z_bits, float) / st.rate_bps + st.delay_prop_s, np.inf)
