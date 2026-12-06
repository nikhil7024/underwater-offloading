"""Link impairments for experiment S6 (link realism; STUDY_PLAN §5, added 6 Dec 2026 at the guide's request).

The ideal link of models/acoustic.py (deterministic, no loss, no interference, rate = min(Shannon, e·B)) stays the
default. S6 adds, per acoustic transmission, three impairments; each formula points to its PARAMETERS.md row (§F):

  received level  RL = SL(P_tx) - TL(d) - X                      dB re 1 µPa   (F4, F1-F2 of acoustic.py; X = F7)
  shadowing       X ~ N(0, sigma^2), sigma = 2 dB                             [B10 §3.2, Fig. 10b, 20-34 kHz]
  SINR            S / (N·B + sum_i I_i)   (all powers linear)                 structure of [SHU Eq. (6)], with
                  I_i = RL of every acoustic transmission active elsewhere   interferer levels from geometry
                  when this one starts (co-channel: one shared 18-34 kHz band, no FDMA/CDMA)       [ASSUMPTION]
  bit error rate  BPSK, Eb/N0 = SINR · B / R · G:  BER = 0.5 erfc(sqrt(Eb/N0))   [ASSUMPTION: uncoded BPSK;
                  the standard BPSK result, cited without a source in the paper (review 2 N8; DHANDA Eq. (10)
                  uses the same mapping)]; G = processing gain
                  (0 dB worst case, 10 dB for a spread-spectrum modem)        [ASSUMPTION]
  packet error    PER = 1 - (1 - BER)^L,  L = 1024-bit data packets            [B10 Table 1; form as C2 Eq. (2)]
  retransmission  each packet is resent until received (ARQ, instant ACK) [ASSUMPTION]: a transmission of n
                  packets takes n + NegBin(n, 1 - PER) packet airtimes.
  retry limit     (review 2 N1, 6 Dec) optional: each packet is sent at most 1 + R times, R = max_retries;
                  if a packet fails all 1 + R times the sender gives up, the stage ends after the airtime used so
                  far, the modem is freed and the task fails. R = 1 and 3, the limits [D1, p. 6] tests per acoustic leg (applied per packet here: ASSUMPTION); None = no limit.

Approximation (stated in the paper): SINR is evaluated once, when a transmission starts, from the transmissions
active at that moment; a later-starting interferer does not change it.
Random draws use generators seeded from (scenario seed, link / task identifiers), so every method sees the same
shadowing value on the same link in the same slot and the same retransmission draw for the same task stage
(common random numbers for the paired tests).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import acoustic as ac


@dataclass(frozen=True)
class ImpairmentConfig:
    shadowing: bool = False        # X ~ N(0, sigma^2) on every link (signal and interferers)
    sigma_db: float = 2.0          # PARAMETERS §F "Shadowing sigma" [B10]
    interference: bool = False     # co-channel interference from concurrent acoustic transmissions
    gain_db: float = 0.0           # processing gain G [ASSUMPTION: 0 dB worst case, 10 dB spread spectrum]
    packet_bits: int = 1024        # PARAMETERS §F "Packet size" [B10 Table 1]
    max_retries: int | None = None  # review 2 N1: retries per packet before giving up [D1: 0, 1, 3]; None = no limit
    seed_tag: int = 6              # separates S6 random streams from every other stream
    # With an ImpairmentConfig present but both switches off, packet errors from the noise-limited SNR are still
    # drawn (level L1 without shadowing); the ideal link is the absence of an ImpairmentConfig.


def received_level_db(p_tx_w, d_m, link_cfg: ac.LinkConfig, shadow_db=0.0):
    """RL = SL(P) - TL(d) - X  [dB re 1 µPa] (acoustic.py F4, F1-F2; X from F7)."""
    return (ac.source_level_db(p_tx_w, link_cfg.eta, link_cfg.depth_m)
            - ac.transmission_loss_db(d_m, link_cfg.f_khz, link_cfg.k_spread) - shadow_db)


def noise_band_db(link_cfg: ac.LinkConfig):
    """N(f) + 10 log10 B  [dB re 1 µPa^2] (acoustic.py F3)."""
    return ac.noise_psd_db(link_cfg.f_khz, link_cfg.shipping, link_cfg.wind_mps) + 10 * math.log10(link_cfg.bandwidth_hz)


def sinr_db(signal_db, interferer_db, noise_db):
    """SINR = S / (N + sum I) with every term given in dB; interferer_db may be empty."""
    i_lin = float(np.sum(10 ** (np.asarray(interferer_db, float) / 10))) if len(interferer_db) else 0.0
    return signal_db - 10 * math.log10(10 ** (noise_db / 10) + i_lin)


def ber_bpsk(sinr_db_value, rate_bps, bandwidth_hz, gain_db=0.0):
    """BER = 0.5 erfc(sqrt(Eb/N0)), Eb/N0 = SINR · B / R · G (linear). [ASSUMPTION: uncoded BPSK; standard result]"""
    ebn0 = 10 ** ((sinr_db_value + gain_db) / 10) * bandwidth_hz / rate_bps
    return 0.5 * math.erfc(math.sqrt(max(ebn0, 0.0)))


def per_packet(ber, packet_bits=1024):
    """PER = 1 - (1 - BER)^L (independent bit errors, no FEC). [form of C2 Eq. (2); L from B10 Table 1]"""
    if ber <= 0.0:
        return 0.0
    return -math.expm1(packet_bits * math.log1p(-min(ber, 1.0))) if ber < 1.0 else 1.0


def transmissions_needed(n_packets, per, rng):
    """Total packet transmissions until all n packets are received once (ARQ): n + NegBin(n, 1 - PER).
    Returns math.inf when PER is (numerically) 1: the transmission can never finish."""
    if n_packets <= 0:
        return 0
    if per <= 0.0:
        return n_packets
    if per >= 1.0 - 1e-12:
        return math.inf
    return n_packets + int(rng.negative_binomial(n_packets, 1.0 - per))


def transmissions_limited(n_packets, per, max_retries, rng):
    """ARQ with at most 1 + R transmissions per packet (R = max_retries), packets sent in order.
    Returns (packet transmissions used, gave_up). A packet fails all 1 + R tries with probability q = PER^(1+R);
    the sender stops at the first such packet (gave_up = True) after its 1 + R tries. A packet that gets through
    needs k tries with P(k | success) = PER^(k-1) (1 - PER) / (1 - q), k = 1..1+R (drawn by inverse CDF)."""
    if n_packets <= 0:
        return 0, False
    if per <= 0.0:
        return n_packets, False
    tries = 1 + int(max_retries)
    if per >= 1.0 - 1e-12:
        return tries, True
    q = per ** tries
    u = rng.random(n_packets)
    v = rng.random(n_packets)
    failed = np.flatnonzero(u < q)
    k_ok = np.floor(np.log1p(-v * (1.0 - q)) / math.log(per)).astype(int) + 1
    k_ok = np.minimum(k_ok, tries)
    if failed.size == 0:
        return int(k_ok.sum()), False
    j = int(failed[0])
    return int(k_ok[:j].sum()) + tries, True


def stream(seed, *ids):
    """A generator seeded from the scenario seed and integer identifiers (common random numbers)."""
    return np.random.default_rng([int(seed if seed is not None else 0) & 0xFFFFFFFF] + [int(i) & 0xFFFFFFFF for i in ids])
