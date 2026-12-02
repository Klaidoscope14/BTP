"""
Exact solver for small fixed-order routes.

Finds the cheapest possible way to drive a route using the *same* decisions
the RL agent has (go direct, or detour to station k and charge to level l),
so the agent's cost can be compared with the true optimum:

    gap = agent_cost / optimal_cost - 1

Method: depth-first branch and bound over the env's own transition model
(EVRPEnv.simulate), so costs are exactly what the env would charge.

  * Lower bound for a partial route: cost so far
        + distance cost of the remaining route driven directly
          (detours only ever add distance — triangle inequality)
        + energy still to buy (remaining direct energy - battery)
          priced at the cheapest price anywhere on the map.
  * Branches that can't finish the route are cut using the env's exact
    min-battery table (EVRPEnv.valid_legs).
  * Memo on (leg, battery, time): a state reached again at no lower cost is
    skipped. Charge levels that collapse to the same target are merged.

The result is proven optimal unless the time limit / node limit is hit, in
which case the best route found so far is returned with proven=False.
Search effort grows exponentially with route length. This pure-Python
version manages ~14 customers in about a second; `rust/evrp_core` runs the
identical search ~100x faster (30 customers in a few seconds) and is used
automatically when built (see solve_optimal's `backend`).
"""

from __future__ import annotations

import time as _time
from dataclasses import dataclass, field
from typing import List, Optional

EPS = 1e-9


@dataclass
class SolveResult:
    cost: float                      # objective of the best route found
    actions: List[int] = field(default_factory=list)
    proven: bool = False             # True if the search finished
    nodes: int = 0
    seconds: float = 0.0

    @property
    def feasible(self) -> bool:
        return bool(self.actions) and self.cost < float("inf")


def leg_objective(leg) -> float:
    """What the solver minimises for one leg (cost plus any penalties)."""
    return getattr(leg, "objective", leg.cost)


def rust_available() -> bool:
    try:
        import evrp_core  # noqa: F401
        return True
    except ImportError:
        return False


def solve_optimal(env, time_limit: float = 60.0, max_nodes: Optional[int] = None,
                  backend: str = "auto", incumbent=None, threads: int = 1) -> SolveResult:
    """Optimal plan for the route `env` was last reset to, starting from the
    env's current state. Does not modify the env.

    backend: "rust" (rust/evrp_core, same algorithm, much faster), "python"
    (this file, the reference implementation) or "auto" (Rust if it is built,
    else Python).
    incumbent: optional (cost, actions) of a known feasible plan from the
    current state (e.g. plan_cost of a heuristic's plan); the search starts
    with it as the best-so-far, proves it optimal or finds a cheaper plan.
    threads: > 1 runs the Rust search on that many threads (same optimum, all
    threads share the best cost; node counts then differ from the serial
    search). The Python backend is always serial."""
    if backend not in ("auto", "rust", "python"):
        raise ValueError("backend must be 'auto', 'rust' or 'python'")
    if backend == "rust" or (backend == "auto" and rust_available()):
        return _solve_rust(env, time_limit, max_nodes, incumbent, threads)
    return _solve_python(env, time_limit, max_nodes, incumbent)


def plan_cost(env, actions) -> Optional[float]:
    """Objective of driving `actions` from the env's current state (None if
    the plan runs flat or is too short). Uses env.simulate; the env is not
    changed."""
    node, b, t, cost = env.current_node_idx, env.battery, env.time, 0.0
    legs = range(env.leg_index, len(env.mandatory_sequence))
    if len(actions) < len(legs):
        return None
    for leg, a in zip(legs, actions):
        r = env.simulate(node, b, t, leg, int(a))
        if r is None:
            return None
        cost += leg_objective(r)
        node, b, t = r.target, r.battery, r.time
    return cost


def _f64(a) -> bytes:
    """A float array as raw float64 bytes (Rust reads them without building a
    Python list; values identical to .tolist())."""
    import numpy as np
    return np.ascontiguousarray(a, dtype=np.float64).tobytes()


def _rust_problem(env, time_limit, max_nodes) -> dict:
    """Everything the Rust solver (and the Rust action mask) needs: scalars and
    small lists as Python values, the large arrays as float64 bytes.
    float32 map data is widened exactly as World.dist / price_at return it."""
    import numpy as np
    w = env.world
    return {
        "n": int(w.num_nodes),
        "dist": _f64(w.distance_matrix),
        "seq": [int(x) for x in env.mandatory_sequence],
        "stations": [int(s.index) for s in w.stations],
        "prices": _f64(w.price_schedule),
        "levels": [float(l) for l in env.charge_levels],
        "cap": float(w.battery_capacity),
        "cons": float(w.consumption_per_dist),
        "rates": [float(r) for r in env.leg_rate],
        # Track 4: road traffic tables (this episode's day) and the cost of time
        **_traffic_problem(env),
        "uniform": bool(env.uniform_rate),
        "speed": float(w.speed),
        "charge_rate": float(w.charge_rate),
        "dpc": float(w.distance_cost_per_unit),
        "need": [float(x) for x in env.min_battery_on_arrival],
        "tw_earliest": [float(x) for x in env.tw_earliest],
        "tw_latest": [float(x) for x in env.tw_latest],
        "late_fixed": float(env.late_penalty_fixed),
        "late_per_hour": float(env.late_penalty_per_hour),
        "service": float(w.service_time),
        "clamp": bool(getattr(env, "clamp_to_finish", False)),
        "e_station_to_end": _f64(env.e_station_to_end),
        "e_suffix": ([float(x) for x in env.e_suffix_min] if w.network is not None else
                     [float(env.e_prefix[-1] - env.e_prefix[j + 1])
                      for j in range(len(env.mandatory_sequence))]),
        "taper": bool(w.has_taper),
        "knee": float(w.taper_soc * w.battery_capacity),
        "taper_k": (float((1.0 - w.taper_end_rate) / (w.battery_capacity - w.taper_soc * w.battery_capacity))
                    if w.has_taper else 0.0),
        "p_min": float(w.price_schedule.min()),
        "node": int(env.current_node_idx),
        "battery": float(env.battery),
        "time": float(env.time),
        "leg": int(env.leg_index),
        "time_limit": float(time_limit),
        "max_nodes": None if max_nodes is None else int(max_nodes),
    }


def _traffic_problem(env) -> dict:
    """Road-network tables and lambda for the Rust solver (empty when off)."""
    import numpy as np
    w = env.world
    n_legs = len(env.mandatory_sequence)
    out = {"lam": float(env.time_cost),
           "t_suffix": ([float(x) for x in env.t_suffix_min] if env.time_cost
                        else [0.0] * n_legs)}
    net = w.network
    if net is None:
        out.update(net=False, slot_h=0.25, nslots=0, tt=[], ef=[], fmax=[], fmin=[], tmin=[])
    else:
        out.update(net=True, slot_h=float(net.slot_hours), nslots=int(net.slots),
                   tt=_f64(net.tt[net.day]), ef=_f64(net.ef[net.day]),
                   fmax=_f64(net.fmax), fmin=_f64(net.emin_dist), tmin=_f64(net.tmin))
    return out


def _solve_rust(env, time_limit, max_nodes, incumbent=None, threads: int = 1) -> SolveResult:
    import evrp_core
    prob = _rust_problem(env, time_limit, max_nodes)
    prob["threads"] = max(1, int(threads))
    if incumbent is not None:
        prob["incumbent_cost"] = float(incumbent[0])
        prob["incumbent_actions"] = [int(a) for a in incumbent[1]]
    cost, actions, proven, nodes, seconds = evrp_core.solve(prob)
    return SolveResult(cost=cost, actions=list(actions), proven=proven,
                       nodes=nodes, seconds=seconds)


def _solve_python(env, time_limit: float = 60.0,
                  max_nodes: Optional[int] = None, incumbent=None) -> SolveResult:
    """Reference implementation (pure Python)."""
    w = env.world
    seq = env.mandatory_sequence
    n_legs = len(seq)
    dpc = w.distance_cost_per_unit
    p_min = float(w.price_schedule.min())

    # suffix[j] = direct distance seq[j] -> seq[j+1] -> ... -> depot
    suffix = [0.0] * (n_legs + 1)
    for j in range(n_legs - 2, -1, -1):
        suffix[j] = w.dist(seq[j], seq[j + 1]) + suffix[j + 1]

    # energy of driving the rest of the route direct after leg j (per-leg rates)
    e_suffix = [float(env.e_prefix[-1] - env.e_prefix[j + 1]) for j in range(n_legs)]

    def lower_bound(node, battery, leg, cost):
        # detours only add distance and energy, so driving the rest direct and
        # buying the missing energy at the cheapest price is a lower bound
        if leg >= n_legs:
            return cost
        d0 = w.dist(node, seq[leg])
        d = d0 + suffix[leg]
        if env.uniform_rate:
            energy = w.energy_for_dist(d)
        elif w.network is None:
            energy = env.leg_energy(d0, leg) + e_suffix[leg]
        else:       # road traffic: least energy over the day (Track 4)
            energy = (env.leg_energy(w.min_energy_dist(node, seq[leg]), leg)
                      + env.e_suffix_min[leg])
        missing = max(0.0, energy - battery)
        lb = cost + d * dpc + missing * p_min
        if env.time_cost:   # cost of time: fastest possible rest of the route, plus
            # charging the missing energy at no more than full power
            lb += env.time_cost * (w.min_travel_time(node, seq[leg]) + env.service(leg)
                                   + env.t_suffix_min[leg] + missing / w.charge_rate)
        return lb

    best = SolveResult(float("inf"))
    if incumbent is not None:
        best.cost, best.actions = float(incumbent[0]), [int(a) for a in incumbent[1]]
    memo = {}
    path: List[int] = []
    start = _time.perf_counter()
    stop = [False]
    nodes = [0]

    def dfs(node, battery, t, leg, cost):
        if stop[0]:
            return
        nodes[0] += 1
        if nodes[0] % 2048 == 0:
            if _time.perf_counter() - start > time_limit or (
                    max_nodes is not None and nodes[0] > max_nodes):
                stop[0] = True
                return
        if leg >= n_legs:
            if cost < best.cost - EPS:
                best.cost = cost
                best.actions = list(path)
            return

        key = (leg, round(battery, 6), round(t, 6))
        seen = memo.get(key)
        if seen is not None and seen <= cost + EPS:
            return
        memo[key] = cost

        children, outcomes = [], set()
        for a, r in env.valid_legs(node, battery, t, leg):
            c = cost + leg_objective(r)
            sig = (round(r.battery, 6), round(r.time, 6), round(c, 9))
            if sig in outcomes:
                continue                     # same outcome as a cheaper-indexed action
            outcomes.add(sig)
            lb = lower_bound(r.target, r.battery, leg + 1, c)
            if lb < best.cost - EPS:
                children.append((lb, a, r, c))
        children.sort(key=lambda x: x[0])
        for lb, a, r, c in children:
            if lb >= best.cost - EPS:
                break
            path.append(a)
            dfs(r.target, r.battery, r.time, leg + 1, c)
            path.pop()

    dfs(env.current_node_idx, env.battery, env.time, env.leg_index, 0.0)
    best.proven = not stop[0]
    best.nodes = nodes[0]
    best.seconds = _time.perf_counter() - start
    return best
