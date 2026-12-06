"""Helpers shared by methods. No physics here: only bookkeeping on the simulator's own route preview (State.plan)."""
from __future__ import annotations


def free_times(state):
    """Earliest time each known resource is free, from the backlog: t_now + remaining work [s]."""
    return {key: state.t_s + work for key, (_, work) in state.backlog.items()}


def estimate_finish(state, branches, free):
    """FCFS estimate of when a route would finish if started now, given `free` (resource -> time it frees up).
    Walks each branch stage by stage: start = max(ready, free[r]); end = start + service; ready = end + propagation.
    Returns (finish_time, updates) where updates are the new free times this route would cause.
    Limitation: resources downstream only know the current backlog, not tasks still in flight towards them."""
    upd, finish = {}, state.t_s
    for br in branches:
        ready = state.t_s
        for st in br:
            start = max(ready, upd.get(st.resource, free.get(st.resource, state.t_s)))
            end = start + st.service_s
            upd[st.resource] = end
            ready = end + st.prop_after_s
        finish = max(finish, ready)
    return finish, upd
