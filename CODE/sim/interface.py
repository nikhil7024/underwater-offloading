"""The method interface (STUDY_PLAN §3–§4). A method sees a State once per slot and returns one Assignment per
new task:

    class MyMethod(Method):
        name = "my-method"
        def decide(self, state: State) -> dict[int, Assignment]:
            return {t.id: Assignment("auv", auv=int(state.nearest_auv[t.node])) for t in state.new_tasks}

Native decision variables supported now (review #4): target tier, which AUV (relay/server) or a direct node -> buoy
link (added 3 Dec for A14), node transmit power
(an EVO level; None = the range tier), offloaded fraction `split` (partial offloading; the rest runs locally in
parallel). Not yet supported: CPU-share allocation at servers (all servers are FCFS) – add when M5/M6 need it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

TARGETS = ("local", "auv", "buoy", "cloud")


@dataclass(frozen=True)
class TaskView:
    id: int
    node: int
    slot: int
    arrival_s: float
    deadline_s: float
    bits: float
    cycles: float


@dataclass(frozen=True)
class Assignment:
    target: str                    # "local" | "auv" | "buoy" | "cloud"
    auv: int | None = None         # AUV that serves ("auv") or relays ("buoy", "cloud"); None = nearest AUV
    p_tx_w: float | None = None    # node uplink electrical power; None = EVO range tier; else one of EVO levels
    split: float = 1.0             # fraction of bits and cycles offloaded (0..1); ignored for "local"
    via: str = "auv"               # "buoy"/"cloud" only: "auv" = relay through AUV `auv`; "direct" = node -> buoy

    def __post_init__(self):
        if self.target not in TARGETS:
            raise ValueError(f"target must be one of {TARGETS}, got {self.target!r}")
        if not 0.0 <= self.split <= 1.0:
            raise ValueError("split must be in [0, 1]")
        if self.via not in ("auv", "direct"):
            raise ValueError("via must be 'auv' or 'direct'")
        if self.via == "direct" and self.target not in ("buoy", "cloud"):
            raise ValueError("via='direct' only for target 'buoy' or 'cloud'")


@dataclass(frozen=True)
class StagePlan:
    """One stage of a route as the engine will run it (no queueing): resource key, service time, propagation after."""
    resource: tuple
    kind: str            # "tx" or "cpu"
    service_s: float
    prop_after_s: float
    energy_j: dict = field(default_factory=dict)   # component -> J the engine charges for this stage (added 3 Dec
                                                   # for cost-based methods M5/M6; from models.energy)


@dataclass
class State:
    """Read-only snapshot handed to Method.decide. Do not mutate."""
    slot: int
    t_s: float
    new_tasks: list                 # list[TaskView] arriving now
    nearest_auv: object             # np.ndarray (N,)
    link_node_auv: dict             # {"rate_bps","feasible","prop_s","p_tx_w","snr_db"}: arrays (N, A) at EVO tiers
    link_auv_buoy: dict             # same keys, arrays (A,)
    link_node_buoy: dict            # same keys, arrays (N,) – direct node -> buoy link
    backlog: dict                   # resource key -> (jobs waiting or in service, remaining work [s])
    params: dict                    # CPU speeds, slot, deadline, sat rate/delay (read from the config)
    plan: Callable                  # plan(task, assignment) -> list of branches (list[StagePlan]) or None if infeasible


class Method:
    name = "base"

    def reset(self, scenario, cfg):
        """Called once before a run (e.g. to build per-run structures)."""

    def decide(self, state: State) -> dict:
        raise NotImplementedError
