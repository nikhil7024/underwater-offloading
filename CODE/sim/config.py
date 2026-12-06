"""Simulation config: JSON file merged onto DEFAULTS (every default points to a PARAMETERS.md row).

Usage:  cfg = load_config("CODE/experiments/default_M.json")   # or load_config(None) for DEFAULTS
Paths inside the config (task_sizes.path) are resolved relative to the config file.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os

DEFAULTS = {
    # --- scenario (PARAMETERS B.6; STUDY_PLAN §4) ---
    "nodes": 20, "auvs": 5,                   # B.6 default M (S 10/3, L 40/10)
    "r_cell_m": 1000.0,                       # B.6 Cell radius; side = sqrt(auvs * pi * r^2) [ASSUMPTION]
    "z_node_m": 180.0, "z_auv_m": 190.0,      # B.1 Node depth / AUV depth (HOU), depth below surface
    "z_buoy_m": 0.0,                          # B.6 buoy at the surface, area centre [ASSUMPTION]
    "auv_layout_seed": 12345,                 # fixed AUV hover points (Lloyd init), same for every run seed
    # --- time and tasks (B.4) ---
    "slot_s": 15.0, "n_slots": 20, "arrival_slots": 10,
    "lambda_per_node_per_slot": 1.0,          # B.6 Arrival rate (Poisson) [ASSUMPTION; swept in S2]
    "deadline_slots": 8,                      # B.4 Deadline 8 x 15 s = 120 s
    "cycles_per_bit": 1e4,                    # B.4 c_b (sweep 1000, 3000, 1e4)
    "cycles_per_bit_range": None,             # [lo, hi]: c_b ~ U[lo, hi] per task, overrides cycles_per_bit
                                              # (review 3 Dec #4; uniform = [ASSUMPTION]); own RNG stream
    "task_sizes": {"source": "msmu", "path": "../../DATA/raw/MSMU-UAV-CO/data",
                   "msmu_min_bits": 2.0e6, "msmu_max_bits": 1.1e7, "min_bits": 1e5, "max_bits": 3e5,
                   "bits": None},                # "bits" used only with source "fixed" (tests)
    # --- CPUs (B.5) ---
    "f_node_hz": 60e6, "f_auv_hz": 1.5e9, "f_buoy_hz": 5.2e9, "f_cloud_hz": 50e9,
    # --- links ---
    "link": {},                               # overrides of models.acoustic.LinkConfig fields (B.1)
    "sat": {"rate_bps": 1e5, "hops": 2, "elevation_deg": 30.0},   # B.5 Buoy-LEO rate / delay
    # --- energy (B.3; models.energy.EnergyConfig) ---
    "energy": {"auv_model": "MARES", "v_current_mps": 0.0, "config": {}, "switches": {}},
    "energy_window_s": 300.0,                 # constant terms (AUV hotel/hover, node listen) over T = 300 s
    # --- accounting (STUDY_PLAN §4, review #8) ---
    "drop_at_deadline": True,
    # --- S6 link impairments (models.impairment.ImpairmentConfig fields); None = ideal link (every other run) ---
    "impairment": None,
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k not in out:
            raise KeyError(f"unknown config key '{k}'")
        out[k] = _merge(out[k], v) if isinstance(out[k], dict) and isinstance(v, dict) and out[k] else v
    return out


def load_config(path=None, overrides=None):
    """Return a plain dict: DEFAULTS <- file <- overrides. Adds '_config_dir' and '_config_hash'."""
    cfg = copy.deepcopy(DEFAULTS)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if path is not None:
        with open(path, encoding="utf-8") as f:
            file_cfg = json.load(f)
        file_cfg.pop("_comment", None)
        cfg = _merge(cfg, file_cfg)
        base_dir = os.path.dirname(os.path.abspath(path))
    if overrides:
        cfg = _merge(cfg, overrides)
    cfg["_config_dir"] = base_dir
    cfg["_config_hash"] = config_hash(cfg)
    return cfg


def config_hash(cfg):
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    if clean.get("impairment") is None:          # added 6 Dec (S6): keeps every earlier config hash unchanged
        clean.pop("impairment", None)
    return hashlib.sha256(json.dumps(clean, sort_keys=True).encode()).hexdigest()[:12]
