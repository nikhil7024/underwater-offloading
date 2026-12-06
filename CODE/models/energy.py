"""Energy model for the study simulator (STUDY_PLAN §4, Day 2, written 2026-12-03).

Implements PARAMETERS.md §A F8-F12 and the B.3 rows. Every component has an on/off switch (S5 / RQ3).

Units: cycles, cycles/s (CPU), bit, bit/s, W, J, s, m/s, kg/m (drag constant K), J·s²/cycle³ (kappa).

Components and sources (full keys in PARAMETERS.md):
  compute, seabed node      E = P_run(f) · C/f             F9b [STM32F7 datasheet DS11532 Rev 9, Table 25:
                                                                  typ. run current, 25 °C; V = 3.3 V ASSUMPTION]
                            (changed 3 Dec, review #6: kappa f^2 C with kappa = 1e-28 underestimates an MCU
                             by ~10^3; kappa kept only as the 'kappa' sensitivity / MSMU reproduction)
  compute, servers          E = kappa f^2 C                 F9  [A1 Eq. (2); HOU Eq. (51) with sigma = 3,
                                                                  E = mu f^sigma T and T = C/f, Eq. (24)]
                            Server static/idle CPU power is NOT modelled: no source in PARAMETERS
                            (UNKNOWN – needs source; review #14). Same for all methods while servers stay on.
  modem listen (nodes)      E = P_listen · t               [EVO: listen 5–285 mW; switch 'listen']
  transmit / receive        E = P (Z/R + t_overhead)       F10 [ASSUMPTION: power x airtime; same form as
                                                                  D8 Eq. (10) and MSMU-UAV-CO E_swarm;
                                                                  HOU Eq. (52) instead inverts Shannon]
  propulsion (moving)       P = (K/eta) |v - v_c|^3        F11 [HOU Eqs. (48), (58)-(59), K = rho Ca Cd / 2;
                                                                  CRUZ Eq. (3); BEL Eq. (1)]
  hover (drag vs current)   P = (K/eta) |v_c|^3            F11 [HOU Eqs. (55)-(56)]
  hotel (on-board load)     P = P_hotel, all the time      F12 [CRUZ Eq. (3); BEL Eq. (1)]
  AUV energy per period     E = P_move t_move + P_hover t_hover   F12 [HOU Eq. (60); D8 Eqs. (13)-(15)]

Deviation from HOU (stated in the fidelity sense): HOU's current field is a Lamb vortex (Eqs. 43-47) and
the relative speed on a leg is averaged over 3 points (Eq. 57). We take a uniform current v_c given by the
caller (PARAMETERS B.3 Ocean current: default 0). HOU has no hotel load; CRUZ and BEL do, and it dominates
at survey speeds (PARAMETERS C-4), so it is a separate switch.
Out of scope (STUDY_PLAN D4): battery state, forced departures.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ------------------------------------------------------------------ switches
@dataclass(frozen=True)
class EnergySwitches:
    """All True = full accounting. For S5 ("propulsion off") set propulsion, hover and hotel to False."""
    compute_local: bool = True
    compute_server: bool = True
    transmit: bool = True
    receive: bool = True
    propulsion: bool = True   # drag power while moving
    hover: bool = True        # drag power against the current while hovering
    hotel: bool = True        # on-board load, during both moving and hovering
    listen: bool = True       # node modem listen power over the horizon (review #14)

    @classmethod
    def no_auv_motion(cls):
        """RQ3 'papers that ignore propulsion' case: compute and radio only."""
        return cls(propulsion=False, hover=False, hotel=False)


# ------------------------------------------------------------------ AUV models
@dataclass(frozen=True)
class AUVModel:
    """Cubic drag model P = (K/eta) v^3 + P_hotel, or D8's constant-power model if kind == 'constant'."""
    name: str
    kind: str = "cubic"            # "cubic" (F11) or "constant" (D8 cross-check only)
    K_kg_per_m: float = 4.0        # drag constant K = rho C_d A / 2
    eta: float = 0.15              # propulsion efficiency
    p_hotel_w: float = 15.0        # on-board load
    p_move_const_w: float = 0.0    # constant model only
    p_hover_const_w: float = 0.0   # constant model only

    @property
    def k_over_eta(self) -> float:
        return self.K_kg_per_m / self.eta


# PARAMETERS B.3 default (Changed 3 Dec, Q6): MARES [VERIFIED: CRUZ, Table I, §IV]
MARES = AUVModel("MARES (CRUZ)", K_kg_per_m=4.0, eta=0.15, p_hotel_w=15.0)
# PARAMETERS B.3 HOU low case: K = 0.5 * 1020 * 0.0314 * 0.117, zeta = 0.8 [VERIFIED: HOU, Table II];
# HOU has no hotel load; PARAMETERS Q6 pairs it with the 15 W hotel load ("HOU + 15 W").
HOU_LOW = AUVModel("HOU low case", K_kg_per_m=0.5 * 1020 * 0.0314 * 0.117, eta=0.8, p_hotel_w=15.0)
# D8 Table 3 (cross-check only, not used in the study): 42 W navigation, 15 W hovering.
D8_CONST = AUVModel("D8 constant", kind="constant", p_hotel_w=0.0, p_move_const_w=42.0, p_hover_const_w=15.0)


# STM32F765/767/768/769 datasheet DS11532 Rev 9, Table 25 (Run mode, flash single bank ART on / AXI SRAM,
# regulator ON), typical IDD at 25 °C, in A: {f_HCLK: (all peripherals enabled, all peripherals disabled)}.
# Same values on alldatasheet.net copy of DocID029041 Rev 4 p.124. Other run-mode tables (24, 26-32) give
# 47-61 mA (enabled) at 60 MHz. Only these two clocks are tabulated for our sweep; 600 MHz (AQN DSP) has
# no power source -> raises (UNKNOWN – needs source).
MCU_RUN_CURRENT_A = {60e6: (0.048, 0.023), 216e6: (0.190, 0.092)}


def mcu_run_power_w(f_cpu_hz, peripherals="enabled", v_supply=3.3):
    """Run-mode electrical power P = I_DD(f) · V_DD. V_DD = 3.3 V is an ASSUMPTION (datasheet typ. values
    hold for 1.7-3.6 V)."""
    if f_cpu_hz not in MCU_RUN_CURRENT_A:
        raise ValueError(f"no datasheet run current for f = {f_cpu_hz:g} Hz (UNKNOWN – needs source)")
    i_en, i_dis = MCU_RUN_CURRENT_A[f_cpu_hz]
    return (i_en if peripherals == "enabled" else i_dis) * v_supply


@dataclass(frozen=True)
class EnergyConfig:
    """Defaults = PARAMETERS.md B.1 / B.3 bold values."""
    node_cpu_model: str = "mcu"    # "mcu" (default, F9b) or "kappa" (old F9 for nodes; sensitivity only)
    node_peripherals: str = "enabled"  # MCU current column; "disabled" = low case
    v_supply: float = 3.3          # ASSUMPTION (DS11532 typ. values: 1.7-3.6 V)
    kappa_node: float = 1e-28      # used only if node_cpu_model == "kappa" [DATASET: MSMU kappa]
    kappa_server: float = 1e-28    # AUV / buoy / cloud servers (B.3) – GHz CPUs, dynamic power only
    p_rx_w: float = 0.8            # B.1 Receive power [EVO]
    p_listen_w: float = 0.005      # B.1 Listen power, EVO lower bound; sensitivity 0.285 W
    auv: AUVModel = MARES          # B.3 / C-4
    switches: EnergySwitches = field(default_factory=EnergySwitches)


# ------------------------------------------------------------------ compute (F8, F9)
def compute_time_s(cycles, f_cpu_hz):
    """F8: t = C / f."""
    return np.asarray(cycles, float) / f_cpu_hz


def compute_energy_j(cycles, f_cpu_hz, kappa):
    """F9: E = kappa f^2 C  [J·s²/cycle³ · cycles²/s² · cycles = J]."""
    return kappa * f_cpu_hz ** 2 * np.asarray(cycles, float)


def mcu_compute_energy_j(cycles, f_cpu_hz, p_run_w):
    """F9b: E = P_run · C/f  [W · cycles/(cycles/s) = J]."""
    return p_run_w * np.asarray(cycles, float) / f_cpu_hz


# ------------------------------------------------------------------ radio (F10)
def radio_energy_j(z_bits, rate_bps, power_w, t_overhead_s=0.0):
    """F10: E = P (Z/R + t_overhead). t_overhead = 0 in the study; 0.2 s only to reproduce MSMU."""
    return power_w * (np.asarray(z_bits, float) / np.asarray(rate_bps, float) + t_overhead_s)


# ------------------------------------------------------------------ AUV motion (F11, F12)
def drag_power_w(speed_rel_mps, auv: AUVModel = MARES):
    """F11: electric power to overcome drag at speed relative to water, (K/eta)|v|^3  [kg/m · m³/s³ = W]."""
    return auv.k_over_eta * np.abs(np.asarray(speed_rel_mps, float)) ** 3


def relative_speed_mps(v_auv, v_current=0.0):
    """HOU Eq. (48): |V_k e_k - V_C|. Scalars (along-track) or 2-/3-vectors (last axis)."""
    d = np.asarray(v_auv, float) - np.asarray(v_current, float)
    return np.abs(d) if d.ndim == 0 else np.linalg.norm(d, axis=-1)


def move_power_w(v_auv, v_current=0.0, auv: AUVModel = MARES, sw: EnergySwitches = EnergySwitches()):
    """Power while moving: drag (switch 'propulsion') + hotel (switch 'hotel')."""
    if auv.kind == "constant":
        return (auv.p_move_const_w if sw.propulsion else 0.0)
    p = drag_power_w(relative_speed_mps(v_auv, v_current), auv) if sw.propulsion else 0.0
    return p + (auv.p_hotel_w if sw.hotel else 0.0)


def hover_power_w(v_current=0.0, auv: AUVModel = MARES, sw: EnergySwitches = EnergySwitches()):
    """Power while hovering: drag against the current (switch 'hover', HOU Eqs. 55-56) + hotel."""
    if auv.kind == "constant":
        return (auv.p_hover_const_w if sw.hover else 0.0)
    p = drag_power_w(relative_speed_mps(0.0, v_current), auv) if sw.hover else 0.0
    return p + (auv.p_hotel_w if sw.hotel else 0.0)


def auv_energy_j(t_move_s, v_auv, t_hover_s, v_current=0.0, auv: AUVModel = MARES,
                 sw: EnergySwitches = EnergySwitches()):
    """F12 / HOU Eq. (60) / D8 Eq. (15): E = P_move t_move + P_hover t_hover."""
    return (move_power_w(v_auv, v_current, auv, sw) * np.asarray(t_move_s, float)
            + hover_power_w(v_current, auv, sw) * np.asarray(t_hover_s, float))


def energy_per_metre_j(v_auv, auv: AUVModel = MARES, v_current=0.0):
    """Energy per metre of track in still water / along-track current: P_move / v  [W / (m/s) = J/m]."""
    return move_power_w(v_auv, v_current, auv) / np.asarray(v_auv, float)


def optimal_speed_mps(auv: AUVModel = MARES):
    """Speed that minimises energy per metre in still water, d/dv[(K/eta v^3 + P_h)/v] = 0
    -> v* = (P_h eta / (2K))^(1/3)  [CRUZ Eq. (6)]."""
    return (auv.p_hotel_w / (2 * auv.k_over_eta)) ** (1 / 3)


def endurance_h(e_battery_j, v_auv, auv: AUVModel = MARES):
    """Hours of continuous motion at v on a full battery (reporting only; no battery logic, D4)."""
    return e_battery_j / move_power_w(v_auv, 0.0, auv) / 3600.0


# ------------------------------------------------------------------ switch-aware facade
class EnergyModel:
    """One object the simulator calls; every method returns 0 for a component that is switched off."""

    def __init__(self, cfg: EnergyConfig = EnergyConfig()):
        self.cfg = cfg
        self.sw = cfg.switches

    def local_compute(self, cycles, f_cpu_hz):
        if not self.sw.compute_local:
            return 0.0 * np.asarray(cycles, float)
        if self.cfg.node_cpu_model == "kappa":
            return compute_energy_j(cycles, f_cpu_hz, self.cfg.kappa_node)
        p = mcu_run_power_w(f_cpu_hz, self.cfg.node_peripherals, self.cfg.v_supply)
        return mcu_compute_energy_j(cycles, f_cpu_hz, p)

    def listen(self, t_s):
        """Node modem listen energy over t_s seconds (same for every method if all nodes listen all the time)."""
        return self.cfg.p_listen_w * np.asarray(t_s, float) if self.sw.listen else 0.0 * np.asarray(t_s, float)

    def server_compute(self, cycles, f_cpu_hz):
        return compute_energy_j(cycles, f_cpu_hz, self.cfg.kappa_server) if self.sw.compute_server else 0.0 * np.asarray(cycles, float)

    def transmit(self, z_bits, rate_bps, p_tx_w):
        return radio_energy_j(z_bits, rate_bps, p_tx_w) if self.sw.transmit else 0.0 * np.asarray(z_bits, float)

    def receive(self, z_bits, rate_bps):
        return radio_energy_j(z_bits, rate_bps, self.cfg.p_rx_w) if self.sw.receive else 0.0 * np.asarray(z_bits, float)

    def auv(self, t_move_s, v_auv, t_hover_s, v_current=0.0):
        return auv_energy_j(t_move_s, v_auv, t_hover_s, v_current, self.cfg.auv, self.sw)
