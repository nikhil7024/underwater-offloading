"""Scenario generator: geometry + task arrivals from a config and a seed (STUDY_PLAN §4).

Geometry (PARAMETERS B.6, all [ASSUMPTION] there): square area of side sqrt(auvs * pi * r_cell^2) (constant AUV
density); AUVs hover at fixed Lloyd (centroidal Voronoi) points that depend only on `auv_layout_seed`; seabed nodes
uniform in the square; one buoy at the centre, at the surface. Depths: node 180 m, AUV 190 m (HOU Table II).

Tasks (PARAMETERS B.4): per node and per arrival slot, Poisson(lambda) tasks arriving at the slot start; size drawn
from the MSMU-UAV-CO task sizes mapped linearly to [1e5, 3e5] bit; cycles = c_b * bits; deadline = arrival + 8 slots.

RNG order (seed): node positions, then for each node, for each arrival slot: Poisson count, then one size draw per
task. This is the same order as CODE/tests/scenario_checks.py, so the two can be cross-checked.
"""
from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass, field

import numpy as np

from .interface import TaskView


def zmap(z, zmin=2.0e6, zmax=1.1e7, lo=1e5, hi=3e5):
    """PARAMETERS B.4 Task data size: Z_uw = lo + (Z - zmin) (hi - lo)/(zmax - zmin)  [ASSUMPTION: linear map]."""
    return lo + (np.asarray(z, float) - zmin) * (hi - lo) / (zmax - zmin)


def task_size_pool(cfg):
    """Array of task sizes (bit) to draw from."""
    ts = cfg["task_sizes"]
    if ts["source"] == "msmu":
        path = ts["path"]
        if not os.path.isabs(path):
            path = os.path.normpath(os.path.join(cfg["_config_dir"], path))
        z = []
        with open(os.path.join(path, "subtask_table.csv"), newline="") as fh:
            for r in csv.DictReader(fh):
                if r["subtask_id"] == "0":                       # one row per user task [DATASET]
                    z.append(float(r["task_data_size"]))
        return zmap(np.array(z), ts["msmu_min_bits"], ts["msmu_max_bits"], ts["min_bits"], ts["max_bits"])
    if ts["source"] == "fixed":                                   # hand-checkable tests only
        return np.array([float(ts["bits"])])
    raise ValueError(f"unknown task_sizes.source {ts['source']!r}")


def place_auvs(n, side, seed=12345, iters=60):
    """Lloyd iteration on a 200 x 200 grid (same as scenario_checks.place_auvs). Returns (n, 2) in m."""
    g = np.linspace(0, side, 200)
    X, Y = np.meshgrid(g, g)
    P = np.c_[X.ravel(), Y.ravel()]
    rng = np.random.default_rng(seed)
    C = P[rng.choice(len(P), n, replace=False)]
    for _ in range(iters):
        lab = np.argmin(((P[:, None, :] - C[None]) ** 2).sum(-1), 1)
        C = np.array([P[lab == i].mean(0) for i in range(n)])
    return C


@dataclass
class Scenario:
    seed: int | None
    side_m: float
    nodes_xyz: np.ndarray          # (N, 3): x, y, depth [m]
    auvs_xyz: np.ndarray           # (A, 3)
    buoy_xyz: np.ndarray           # (3,)
    tasks: list                    # list[TaskView], sorted by arrival, then node, then size
    d_node_auv: np.ndarray = field(init=False)   # (N, A) 3-D distance [m]
    d_auv_buoy: np.ndarray = field(init=False)   # (A,)
    nearest_auv: np.ndarray = field(init=False)  # (N,) index of the closest AUV
    d_node_buoy: np.ndarray = field(init=False)  # (N,) 3-D distance node -> buoy [m]

    def __post_init__(self):
        self.d_node_auv = np.linalg.norm(self.nodes_xyz[:, None, :] - self.auvs_xyz[None, :, :], axis=2)
        self.d_auv_buoy = np.linalg.norm(self.auvs_xyz - self.buoy_xyz[None, :], axis=1)
        self.nearest_auv = self.d_node_auv.argmin(axis=1)
        self.d_node_buoy = np.linalg.norm(self.nodes_xyz - self.buoy_xyz[None, :], axis=1)

    @property
    def n_nodes(self):
        return len(self.nodes_xyz)

    @property
    def n_auvs(self):
        return len(self.auvs_xyz)


CB_STREAM = 7919   # c_b draws use their own stream, so positions, arrivals and sizes stay identical to the scalar case


def _make_tasks(raw, cfg, seed=None):
    """raw: list of (arrival_s, node, bits) sorted. Returns list[TaskView].
    c_b: cfg["cycles_per_bit"] for every task, or U[lo, hi] per task if cfg["cycles_per_bit_range"] is set."""
    d = cfg["deadline_slots"] * cfg["slot_s"]
    rng_cb = cfg.get("cycles_per_bit_range")
    if rng_cb:
        lo, hi = map(float, rng_cb)
        cb = np.random.default_rng([0 if seed is None else int(seed), CB_STREAM]).uniform(lo, hi, len(raw))
    else:
        cb = np.full(len(raw), float(cfg["cycles_per_bit"]))
    return [TaskView(id=i, node=int(n), slot=int(round(t / cfg["slot_s"])), arrival_s=float(t),
                     deadline_s=float(t) + d, bits=float(z), cycles=float(cb[i] * z))
            for i, (t, n, z) in enumerate(raw)]


def generate(cfg, seed) -> Scenario:
    rng = np.random.default_rng(seed)
    N, A = cfg["nodes"], cfg["auvs"]
    side = math.sqrt(A * math.pi * cfg["r_cell_m"] ** 2)
    auv_xy = place_auvs(A, side, cfg["auv_layout_seed"])
    nodes_xy = rng.uniform(0, side, (N, 2))
    pool = task_size_pool(cfg)
    raw = []
    for n in range(N):
        for s in range(cfg["arrival_slots"]):
            for _ in range(rng.poisson(cfg["lambda_per_node_per_slot"])):
                raw.append((s * cfg["slot_s"], n, rng.choice(pool)))
    raw.sort()
    nodes = np.c_[nodes_xy, np.full(N, cfg["z_node_m"])]
    auvs = np.c_[auv_xy, np.full(A, cfg["z_auv_m"])]
    buoy = np.array([side / 2, side / 2, cfg["z_buoy_m"]])
    return Scenario(seed, side, nodes, auvs, buoy, _make_tasks(raw, cfg, seed))


def explicit(cfg, nodes_xyz, auvs_xyz, buoy_xyz, tasks):
    """Hand-built scenario for tests. tasks: list of (slot, node, bits)."""
    raw = sorted((s * cfg["slot_s"], n, b) for s, n, b in tasks)
    return Scenario(None, float("nan"), np.asarray(nodes_xyz, float), np.asarray(auvs_xyz, float),
                    np.asarray(buoy_xyz, float), _make_tasks(raw, cfg))
