"""Event-driven simulator (STUDY_PLAN §4; decisions of 3 Dec in STUDY_PLAN §11).

Physics comes only from CODE/models (acoustic, energy, satellite); this file contains no formula of its own except
time bookkeeping (end = start + service) and the pro-rata share of a stage cut at the deadline.

Resources (each a FCFS queue with one server) [ASSUMPTIONS, PARAMETERS B.6]:
  ("cpu_node", n)   node n's MCU
  ("chan", j)       AUV j's half-duplex acoustic modem: node->AUV uploads AND AUV->buoy relays share it
  ("cpu_auv", j)    AUV j's edge CPU
  ("cpu_buoy",)     buoy CPU          ("sat",) buoy->LEO link          ("cpu_cloud",) cloud CPU
  ("chan_buoy",)    buoy's acoustic modem, used by DIRECT node->buoy uploads only (added 3 Dec for A14). AUV->buoy
                   relays hold only the AUV modem, so a relay and a direct upload may overlap at the buoy
                   [ASSUMPTION: optimistic for mixed use; a stage holds one resource]
A link stage holds its resource for the airtime Z/R; propagation d/c follows without holding it.

Routes (a branch is a sequence of stages; a task has 1 branch, or 2 if split in (0, 1)):
  local : cpu_node
  auv   : chan_j (node->AUV j) -> cpu_auv_j
  buoy  : chan_j (node->AUV j) -> chan_j (AUV j->buoy) -> cpu_buoy
  cloud : chan_j (node->AUV j) -> chan_j (AUV j->buoy) -> sat -> cpu_cloud
  buoy/cloud with via="direct": chan_buoy (node->buoy) -> cpu_buoy | sat -> cpu_cloud   [A14 §3, Eq. (13)]
  split x: offloaded branch carries x·bits and x·cycles; local branch (1-x)·cycles; task ends when both end.
Result download is ignored (PARAMETERS B.4).

Accounting (STUDY_PLAN §4, review #8), drop_at_deadline = True:
  a stage that would start at or after the deadline is not run; a stage running at the deadline is cut there and its
  energy counted pro rata; propagation that would arrive after the deadline ends the task at the deadline. A task
  that is not complete by its deadline fails. All branches of a failed task stop. drop_at_deadline = False serves
  every task to completion (success = finish <= deadline).
Energy components: node_compute, server_compute_{auv,buoy,cloud}, node_tx, auv_tx, auv_rx, buoy_rx (per task, from
models.energy) and node_listen, auv_hover (constant terms over energy_window_s). Satellite transmit energy is NOT
counted: no buoy satellite-modem power in PARAMETERS (UNKNOWN – needs source). buoy_rx uses the S2C receive
power 0.8 W [ASSUMPTION: the buoy carries the same S2C modem]; AUV->buoy uses the EVO tier for that distance.
"""
from __future__ import annotations

import dataclasses
import heapq
import itertools
import math
import time
from collections import deque

import numpy as np

from models import acoustic as ac
from models import energy as en
from models import satellite as sat
from models import impairment as imp
from .interface import Assignment, Method, StagePlan, State

EVO_POWER_LEVELS_W = (2.8, 8.0, 35.0, 65.0)    # PARAMETERS B.1 Transmit power [EVO]
INF = float("inf")


class Infeasible(Exception):
    pass


@dataclasses.dataclass
class _Stage:
    resource: tuple
    kind: str
    service_s: float
    energy_j: dict          # component -> J for the full service time
    prop_after_s: float = 0.0
    link: tuple | None = None   # S6 only: (tx_id, rx_id, tx_xyz, rx_xyz, p_tx_w, rate_bps) of an acoustic stage


@dataclasses.dataclass
class _Branch:
    stages: list
    idx: int = 0
    tx_s: float = 0.0
    prop_s: float = 0.0
    queue_s: float = 0.0
    compute_s: float = 0.0
    end_s: float | None = None
    done: bool = False


@dataclasses.dataclass
class _TaskRun:
    view: object
    assignment: Assignment | None
    branches: list
    failed: bool = False
    fail_reason: str = ""
    fail_s: float | None = None
    finish_s: float | None = None


class _Resource:
    __slots__ = ("key", "queue", "busy", "busy_until", "current")

    def __init__(self, key):
        self.key, self.queue, self.busy, self.busy_until, self.current = key, deque(), False, 0.0, None


class Simulator:
    def __init__(self, cfg, scenario):
        self.cfg, self.sc = cfg, scenario
        lk = dict(cfg["link"])
        if lk.get("shadowing"):
            raise NotImplementedError("shadowing is not an experiment in this study (STUDY_PLAN §2, review #2)")
        self.link_cfg = ac.LinkConfig(**lk)
        e = cfg["energy"]
        ecfg = en.EnergyConfig(auv=getattr(en, e["auv_model"]),
                               switches=en.EnergySwitches(**e["switches"]), **e["config"])
        self.em = en.EnergyModel(ecfg)
        self.v_current = e["v_current_mps"]
        s = cfg["sat"]
        self.sat_rate = s["rate_bps"]
        self.sat_delay = sat.delay_s(hops=s["hops"], elevation_deg=s["elevation_deg"])
        self.f = dict(node=cfg["f_node_hz"], auv=cfg["f_auv_hz"], buoy=cfg["f_buoy_hz"], cloud=cfg["f_cloud_hz"])
        # link tables at the EVO range tiers (static: fixed positions, no shadowing)
        self.L_na = ac.link(scenario.d_node_auv.ravel(), self.link_cfg)
        self.L_ab = ac.link(scenario.d_auv_buoy, self.link_cfg)
        self.L_nb = ac.link(scenario.d_node_buoy, self.link_cfg)
        self._link_cache = {}
        # S6 link impairments (models/impairment.py); None = ideal link, the default of every other experiment
        ic = cfg.get("impairment")
        self.imp = imp.ImpairmentConfig(**ic) if ic else None
        if self.imp is not None:
            if not cfg["drop_at_deadline"]:
                raise ValueError("impairments need drop_at_deadline (a transmission may never finish)")
            self.noise_db = imp.noise_band_db(self.link_cfg)

    # ------------------------------------------------------------------ links
    def _link(self, d, p_tx_w):
        if p_tx_w is None:
            return None
        if p_tx_w not in EVO_POWER_LEVELS_W:
            raise ValueError(f"p_tx_w must be one of the EVO levels {EVO_POWER_LEVELS_W} W or None")
        key = (round(float(d), 9), p_tx_w)
        if key not in self._link_cache:
            self._link_cache[key] = ac.link(d, dataclasses.replace(self.link_cfg, fixed_p_tx_w=p_tx_w))
        return self._link_cache[key]

    def _node_auv(self, n, j, p_tx_w):
        st = self._link(self.sc.d_node_auv[n, j], p_tx_w)
        if st is None:
            k = n * self.sc.n_auvs + j
            return (bool(self.L_na.feasible[k]), float(self.L_na.rate_bps[k]), float(self.L_na.p_tx_w[k]),
                    float(self.L_na.delay_prop_s[k]))
        return bool(st.feasible[0]), float(st.rate_bps[0]), float(st.p_tx_w[0]), float(st.delay_prop_s[0])

    def _node_buoy(self, n, p_tx_w):
        st = self._link(self.sc.d_node_buoy[n], p_tx_w)
        if st is None:
            return (bool(self.L_nb.feasible[n]), float(self.L_nb.rate_bps[n]), float(self.L_nb.p_tx_w[n]),
                    float(self.L_nb.delay_prop_s[n]))
        return bool(st.feasible[0]), float(st.rate_bps[0]), float(st.p_tx_w[0]), float(st.delay_prop_s[0])

    # ------------------------------------------------------------------ routes
    def _cpu(self, res, cycles, tier):
        f = self.f[tier]
        e = self.em.local_compute(cycles, f) if tier == "node" else self.em.server_compute(cycles, f)
        comp = "node_compute" if tier == "node" else f"server_compute_{tier}"
        return _Stage(res, "cpu", float(en.compute_time_s(cycles, f)), {comp: float(e)})

    # entity ids for S6 (interference geometry and common random numbers): node n -> n, AUV j -> 10000 + j, buoy 20000
    def _pos(self, eid):
        if eid >= 20000:
            return self.sc.buoy_xyz
        return self.sc.auvs_xyz[eid - 10000] if eid >= 10000 else self.sc.nodes_xyz[eid]

    def _tx(self, res, bits, rate, p_tx, prop, tx_comp, rx_comp, ends=None):
        link = None
        if ends is not None:
            link = (ends[0], ends[1], self._pos(ends[0]), self._pos(ends[1]), float(p_tx), float(rate))
        return _Stage(res, "tx", float(ac.airtime_s(bits, rate)),
                      {tx_comp: float(self.em.transmit(bits, rate, p_tx)), rx_comp: float(self.em.receive(bits, rate))},
                      prop, link)

    def build_route(self, task, a: Assignment):
        """Return the list of branches (each a list of _Stage). Raises Infeasible."""
        branches = []
        x = 0.0 if a.target == "local" else a.split
        if x < 1.0:
            branches.append([self._cpu(("cpu_node", task.node), task.cycles * (1.0 - x), "node")])
        if x > 0.0 and a.via == "direct":
            bits, cyc = task.bits * x, task.cycles * x
            ok, rate, p, prop = self._node_buoy(task.node, a.p_tx_w)
            if not ok:
                raise Infeasible(f"node {task.node} -> buoy link infeasible")
            st = [self._tx(("chan_buoy",), bits, rate, p, prop, "node_tx", "buoy_rx", (task.node, 20000))]
            if a.target == "buoy":
                st.append(self._cpu(("cpu_buoy",), cyc, "buoy"))
            else:
                st.append(_Stage(("sat",), "tx", float(ac.airtime_s(bits, self.sat_rate)), {}, self.sat_delay))
                st.append(self._cpu(("cpu_cloud",), cyc, "cloud"))
            branches.append(st)
        elif x > 0.0:
            j = int(self.sc.nearest_auv[task.node]) if a.auv is None else int(a.auv)
            if not 0 <= j < self.sc.n_auvs:
                raise ValueError(f"AUV index {j} out of range")
            bits, cyc = task.bits * x, task.cycles * x
            ok, rate, p, prop = self._node_auv(task.node, j, a.p_tx_w)
            if not ok:
                raise Infeasible(f"node {task.node} -> AUV {j} link infeasible")
            st = [self._tx(("chan", j), bits, rate, p, prop, "node_tx", "auv_rx", (task.node, 10000 + j))]
            if a.target == "auv":
                st.append(self._cpu(("cpu_auv", j), cyc, "auv"))
            else:
                if not self.L_ab.feasible[j]:
                    raise Infeasible(f"AUV {j} -> buoy link infeasible")
                st.append(self._tx(("chan", j), bits, float(self.L_ab.rate_bps[j]), float(self.L_ab.p_tx_w[j]),
                                   float(self.L_ab.delay_prop_s[j]), "auv_tx", "buoy_rx", (10000 + j, 20000)))
                if a.target == "buoy":
                    st.append(self._cpu(("cpu_buoy",), cyc, "buoy"))
                else:
                    st.append(_Stage(("sat",), "tx", float(ac.airtime_s(bits, self.sat_rate)), {}, self.sat_delay))
                    st.append(self._cpu(("cpu_cloud",), cyc, "cloud"))
            branches.append(st)
        return branches

    def plan(self, task, a):
        """Public, side-effect-free route preview for methods (State.plan)."""
        try:
            return [[StagePlan(s.resource, s.kind, s.service_s, s.prop_after_s, dict(s.energy_j)) for s in b]
                    for b in self.build_route(task, a)]
        except Infeasible:
            return None

    # ------------------------------------------------------------------ event engine
    def _push(self, t, kind, payload):
        heapq.heappush(self.heap, (t, next(self.seq), kind, payload))

    def _res(self, key):
        r = self.res.get(key)
        if r is None:
            r = self.res[key] = _Resource(key)
        return r

    def _fail(self, tr, t, reason):
        if not tr.failed:
            tr.failed, tr.fail_s, tr.fail_reason = True, t, reason

    def _arrive(self, t, job):
        tr, br = job
        if tr.failed:
            return
        r = self._res(br.stages[br.idx].resource)
        r.queue.append((tr, br, t))
        if not r.busy:
            self._start(r, t)

    def _start(self, r, t):
        drop = self.cfg["drop_at_deadline"]
        while r.queue:
            tr, br, t_enq = r.queue.popleft()
            if tr.failed:
                continue
            dl = tr.view.deadline_s
            if drop and t >= dl:
                br.queue_s += dl - t_enq
                self._fail(tr, dl, f"deadline reached waiting for {r.key[0]}")
                continue
            stg = br.stages[br.idx]
            service, scale, gave_up = stg.service_s, 1.0, False
            if self.imp is not None and stg.link is not None:
                scale, gave_up = self._impaired_scale(tr, br, stg, t)
                service = stg.service_s * scale
            end, frac = t + service, 1.0
            if drop and end > dl:
                frac = (dl - t) / service if service > 0 else 1.0
                end = dl
            br.queue_s += t - t_enq
            r.busy, r.busy_until, r.current = True, end, (tr, br, frac, t, scale, gave_up)
            if self.imp is not None and stg.link is not None:
                self.active_tx[r.key] = (stg.link[0], stg.link[2], stg.link[4], end)
            self._push(end, "done", r)
            return
        r.busy, r.current = False, None

    def _impaired_scale(self, tr, br, stg, t):
        """S6: (airtime factor = packet transmissions / packets, gave_up) of an acoustic stage starting at t.
        gave_up is True only with a retry limit (review 2 N1), when a packet failed all its tries."""
        c, lk = self.imp, stg.link
        tx_id, rx_id, tx_xyz, rx_xyz, p_tx, rate = lk
        slot = int(t // self.cfg["slot_s"])
        seed = self.sc.seed

        def shadow(a, b):
            return imp.stream(seed, c.seed_tag, 1, a, b, slot).normal(0.0, c.sigma_db) if c.shadowing else 0.0
        d = float(ac.slant_distance_m(tx_xyz, rx_xyz))
        s_db = float(imp.received_level_db(p_tx, d, self.link_cfg, shadow(tx_id, rx_id)))
        i_db = []
        if c.interference:
            for key, (o_tx, o_xyz, o_p, o_end) in self.active_tx.items():
                if o_end > t and o_tx != tx_id:
                    o_d = max(float(ac.slant_distance_m(o_xyz, rx_xyz)), 1.0)
                    i_db.append(float(imp.received_level_db(o_p, o_d, self.link_cfg, shadow(o_tx, rx_id))))
        sinr = imp.sinr_db(s_db, i_db, self.noise_db)
        per = imp.per_packet(imp.ber_bpsk(sinr, rate, self.link_cfg.bandwidth_hz, c.gain_db), c.packet_bits)
        n = max(1, math.ceil(stg.service_s * rate / c.packet_bits))
        bi = tr.branches.index(br)
        rng = imp.stream(seed, c.seed_tag, 2, tr.view.id, bi, br.idx)
        if c.max_retries is None:                     # unlimited ARQ: exactly the original S6 path and draws
            n_tx, gave_up = imp.transmissions_needed(n, per, rng), False
        else:
            n_tx, gave_up = imp.transmissions_limited(n, per, c.max_retries, rng)
        self.link_log.append((tr.view.id, br.idx, sinr, per, n, n_tx, gave_up))
        return n_tx / n, gave_up

    def _done(self, t, r):
        tr, br, frac, t_start, scale, gave_up = r.current
        stg = br.stages[br.idx]
        served = t - t_start
        if r.key in self.active_tx and self.active_tx[r.key][3] <= t + 1e-12:
            del self.active_tx[r.key]
        for comp, e in stg.energy_j.items():
            # S6: energy grows with the airtime actually used (retransmissions); scale 1 keeps the exact old path
            share = frac if scale == 1.0 else (served / stg.service_s if stg.service_s > 0 else 1.0)
            self.energy[comp] = self.energy.get(comp, 0.0) + e * share
        if stg.kind == "tx":
            br.tx_s += served
        else:
            br.compute_s += served
        if frac < 1.0:
            self._fail(tr, t, f"deadline reached in service at {r.key[0]}")
        elif gave_up:                                 # review 2 N1: retry limit reached, modem freed, task fails
            self._fail(tr, t, f"ARQ retry limit reached at {r.key[0]}")
        elif not tr.failed:
            nxt = t + stg.prop_after_s
            dl = tr.view.deadline_s
            if self.cfg["drop_at_deadline"] and nxt > dl:
                br.prop_s += dl - t
                self._fail(tr, dl, "deadline reached in propagation")
            else:
                br.prop_s += stg.prop_after_s
                br.idx += 1
                if br.idx < len(br.stages):
                    self._push(nxt, "arrive", (tr, br))
                else:
                    br.done, br.end_s = True, nxt
                    if all(b.done for b in tr.branches):
                        tr.finish_s = max(b.end_s for b in tr.branches)
        self._start(r, t)

    def _advance(self, t_until):
        while self.heap and self.heap[0][0] <= t_until:
            t, _, kind, payload = heapq.heappop(self.heap)
            self._arrive(t, payload) if kind == "arrive" else self._done(t, payload)

    # ------------------------------------------------------------------ state for methods
    def _state(self, k, t, new):
        backlog = {}
        for key, r in self.res.items():
            work = sum(br.stages[br.idx].service_s for _, br, _ in r.queue)
            n = len(r.queue)
            if r.busy:
                work += max(r.busy_until - t, 0.0)
                n += 1
            backlog[key] = (n, work)
        N, A = self.sc.n_nodes, self.sc.n_auvs

        def tab(L, shape):
            return {"rate_bps": L.rate_bps.reshape(shape), "feasible": L.feasible.reshape(shape),
                    "prop_s": L.delay_prop_s.reshape(shape), "p_tx_w": L.p_tx_w.reshape(shape),
                    "snr_db": L.snr_db.reshape(shape)}
        params = dict(f_node_hz=self.f["node"], f_auv_hz=self.f["auv"], f_buoy_hz=self.f["buoy"],
                      f_cloud_hz=self.f["cloud"], slot_s=self.cfg["slot_s"], sat_rate_bps=self.sat_rate,
                      sat_delay_s=self.sat_delay, deadline_s=self.cfg["deadline_slots"] * self.cfg["slot_s"],
                      evo_power_levels_w=EVO_POWER_LEVELS_W)
        return State(slot=k, t_s=t, new_tasks=list(new), nearest_auv=self.sc.nearest_auv,
                     link_node_auv=tab(self.L_na, (N, A)), link_auv_buoy=tab(self.L_ab, (A,)),
                     link_node_buoy=tab(self.L_nb, (N,)),
                     backlog=backlog, params=params, plan=self.plan)

    # ------------------------------------------------------------------ run
    def run(self, method: Method):
        self.heap, self.seq, self.res, self.energy = [], itertools.count(), {}, {}
        self.active_tx, self.link_log = {}, []      # S6 bookkeeping (empty for the ideal link)
        self.runs, self.decide_s = [], []
        method.reset(self.sc, self.cfg)
        by_slot = {}
        for tv in self.sc.tasks:
            by_slot.setdefault(tv.slot, []).append(tv)
        dt = self.cfg["slot_s"]
        for k in range(self.cfg["n_slots"]):
            t = k * dt
            self._advance(t)
            new = by_slot.get(k, [])
            st = self._state(k, t, new)
            t0 = time.perf_counter()
            dec = method.decide(st)
            self.decide_s.append(time.perf_counter() - t0)
            for tv in new:
                if tv.id not in dec:
                    raise ValueError(f"method {method.name!r} returned no assignment for task {tv.id}")
                a = dec[tv.id]
                try:
                    brs = [_Branch(b) for b in self.build_route(tv, a)]
                except Infeasible as ex:
                    tr = _TaskRun(tv, a, [])
                    self._fail(tr, t, f"infeasible: {ex}")
                    self.runs.append(tr)
                    continue
                tr = _TaskRun(tv, a, brs)
                self.runs.append(tr)
                for br in brs:
                    self._push(t, "arrive", (tr, br))
        self._advance(INF)
        # constant terms over the energy window (same for every method)
        W = self.cfg["energy_window_s"]
        self.energy["node_listen"] = float(self.em.listen(W)) * self.sc.n_nodes
        self.energy["auv_hover"] = float(self.em.auv(0.0, 0.0, W, self.v_current)) * self.sc.n_auvs
        return self._result(method)

    def _result(self, method):
        recs = []
        for tr in self.runs:
            tv, a = tr.view, tr.assignment
            success = (not tr.failed and tr.finish_s is not None and tr.finish_s <= tv.deadline_s + 1e-9)
            crit = max(tr.branches, key=lambda b: (b.end_s if b.end_s is not None else -1.0), default=None)
            recs.append(dict(
                id=tv.id, node=tv.node, slot=tv.slot, arrival_s=tv.arrival_s, deadline_s=tv.deadline_s,
                bits=tv.bits, cycles=tv.cycles, target=a.target if a else None,
                via=(None if a is None or a.target in ("local", "auv") else a.via),
                auv=(None if a is None or a.target == "local" or a.via == "direct" else
                     (int(self.sc.nearest_auv[tv.node]) if a.auv is None else int(a.auv))),
                p_tx_w=a.p_tx_w if a else None, split=(0.0 if a is None or a.target == "local" else a.split),
                success=bool(success), finish_s=tr.finish_s, fail_s=tr.fail_s, fail_reason=tr.fail_reason,
                delay_s=(tr.finish_s - tv.arrival_s) if tr.finish_s is not None else None,
                tx_s=crit.tx_s if crit else 0.0, prop_s=crit.prop_s if crit else 0.0,
                queue_s=crit.queue_s if crit else 0.0, compute_s=crit.compute_s if crit else 0.0))
        return SimResult(self.cfg, self.sc.seed, method.name, recs, dict(self.energy), list(self.decide_s),
                         list(self.link_log) if self.imp is not None else None)


@dataclasses.dataclass
class SimResult:
    cfg: dict
    seed: int | None
    method: str
    tasks: list
    energy_j: dict
    decide_s: list
    link_log: list | None = None    # S6: (task id, stage idx, SINR dB, PER, packets, packet transmissions)

    def summary(self):
        n = len(self.tasks)
        ok = [r for r in self.tasks if r["success"]]
        targets = {}
        for r in self.tasks:
            targets[r["target"]] = targets.get(r["target"], 0) + 1
        return dict(method=self.method, seed=self.seed, config_hash=self.cfg.get("_config_hash"), n_tasks=n,
                    success_rate=(len(ok) / n) if n else float("nan"),
                    mean_delay_success_s=float(np.mean([r["delay_s"] for r in ok])) if ok else float("nan"),
                    energy_j={k: round(v, 6) for k, v in sorted(self.energy_j.items())},
                    total_energy_j=float(sum(self.energy_j.values())),
                    decide_s_mean=float(np.mean(self.decide_s)) if self.decide_s else 0.0,
                    decide_s_max=float(np.max(self.decide_s)) if self.decide_s else 0.0,
                    targets=targets, **({"link": self._link_stats()} if self.link_log is not None else {}))

    def _link_stats(self):
        """S6: SINR and retransmission statistics over the acoustic transmissions that started."""
        if not self.link_log:
            return dict(n_tx_stages=0)
        sinr = np.array([x[2] for x in self.link_log])
        per = np.array([x[3] for x in self.link_log])
        fac = np.array([x[5] / x[4] for x in self.link_log], float)
        return dict(n_tx_stages=len(self.link_log), sinr_db_median=float(np.median(sinr)),
                    sinr_db_p10=float(np.percentile(sinr, 10)), per_mean=float(per.mean()),
                    share_per_above_0_5=float((per > 0.5).mean()), share_never_finish=float(np.isinf(fac).mean()),
                    share_gave_up=float(np.mean([bool(x[6]) for x in self.link_log])),
                    airtime_factor_median=float(np.median(fac[np.isfinite(fac)])) if np.isfinite(fac).any() else None)


    def save(self, out_dir):
        """Write config.json, summary.json and tasks.csv (RESEARCH_RULES §7: config next to results)."""
        import csv as _csv
        import json as _json
        import os as _os
        _os.makedirs(out_dir, exist_ok=True)
        with open(_os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
            _json.dump({k: v for k, v in self.cfg.items() if k != "_config_dir"}, f, indent=2, sort_keys=True)
        with open(_os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
            _json.dump(self.summary(), f, indent=2)
        if self.tasks:
            with open(_os.path.join(out_dir, "tasks.csv"), "w", newline="", encoding="utf-8") as f:
                w = _csv.DictWriter(f, fieldnames=list(self.tasks[0].keys()))
                w.writeheader()
                w.writerows(self.tasks)


def run(cfg, scenario, method):
    return Simulator(cfg, scenario).run(method)
