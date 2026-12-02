"""
Road network and time-dependent traffic (Track 4).

A RoadNetwork holds, for the nodes of one map (depot, customers, stations, in
World.all_nodes order):

    dist[i, j]          road distance (km)
    tt[d, s, i, j]      travel time (h) when leaving i in departure slot s of day d
    ef[d, s, i, j]      energy factor: kWh used = distance x leg rate x ef

Slots are 15 minutes (96 a day). Values hold at the middle of each slot and
are interpolated linearly in between, wrapping around midnight. Travel times
are repaired so that leaving later never means arriving earlier (FIFO,
Ichoua, Gendreau & Potvin 2003): with linear interpolation that holds when
consecutive slot values never drop by more than one slot length.

Tables come from a SUMO day simulation (traffic/, phase 4) or, until then,
from synthetic_network(): rush hours, per-road sensitivity and day-to-day
variation on top of the straight-line map. Several days per network; each
episode uses one (World.with_day).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

SLOT_HOURS = 0.25
SLOTS_PER_DAY = 96

# synthetic_network: "auto" builds the tables in Rust (evrp_core.synthetic_tables)
# when it is built, from the same random draws, so the tables are bit-identical;
# "python" forces numpy (the reference; tests compare the two).
SYNTHETIC_BACKEND = "auto"


def _rust_synthetic():
    if SYNTHETIC_BACKEND == "python":
        return None
    try:
        import evrp_core
        return evrp_core if hasattr(evrp_core, "synthetic_tables") else None
    except ImportError:
        return None


@dataclass
class RoadNetwork:
    dist: np.ndarray                 # (n, n) km
    tt: np.ndarray                   # (days, slots, n, n) hours
    ef: np.ndarray                   # (days, slots, n, n) energy factor
    slot_hours: float = SLOT_HOURS
    day: int = 0
    names: Optional[Sequence[str]] = None
    source: str = ""                 # file it was loaded from, or "synthetic"

    def __post_init__(self):
        self.dist = np.asarray(self.dist, dtype=np.float64)
        self.tt = np.asarray(self.tt, dtype=np.float64)
        self.ef = np.asarray(self.ef, dtype=np.float64)
        if self.tt.ndim != 4 or self.tt.shape != self.ef.shape:
            raise ValueError("tt and ef must both be (days, slots, n, n)")
        n = self.dist.shape[0]
        if self.tt.shape[2:] != (n, n):
            raise ValueError("table size does not match the distance matrix")
        if abs(self.tt.shape[1] * self.slot_hours - 24.0) > 1e-9:
            raise ValueError("slots must cover exactly 24 hours")
        self.tt = make_fifo(self.tt, self.slot_hours)
        # road distances are shortest paths: no detour can be shorter
        self.dist = shortest_path_closure(self.dist)
        # bounds over every day and slot (mask safety and solver bounds)
        self.fmin = self.ef.min(axis=(0, 1))
        self.fmax = self.ef.max(axis=(0, 1))
        # lower bounds that hold for ANY path, detours included: shortest-path
        # closures of the fastest times and of the least energies per km
        self.tmin = shortest_path_closure(self.tt.min(axis=(0, 1)))
        self.emin_dist = shortest_path_closure(self.dist * self.fmin)

    @classmethod
    def _prepared(cls, dist, tt, ef, fmin, fmax, tmin, emin_dist, names=None,
                  source="", slot_hours=SLOT_HOURS) -> "RoadNetwork":
        """A network whose tables were already repaired and bounded (what
        __post_init__ computes), e.g. by evrp_core.synthetic_tables."""
        net = object.__new__(cls)
        net.dist, net.tt, net.ef = dist, tt, ef
        net.slot_hours, net.day, net.names, net.source = slot_hours, 0, names, source
        net.fmin, net.fmax, net.tmin, net.emin_dist = fmin, fmax, tmin, emin_dist
        return net

    @property
    def days(self) -> int:
        return self.tt.shape[0]

    @property
    def slots(self) -> int:
        return self.tt.shape[1]

    def with_day(self, day: int) -> "RoadNetwork":
        if not 0 <= day < self.days:
            raise ValueError(f"day {day} out of range 0..{self.days - 1}")
        # a shallow copy shares the (already repaired) tables and bounds;
        # dataclasses.replace would re-run __post_init__ (FIFO repair and three
        # Floyd-Warshall closures) on every episode for nothing
        out = copy.copy(self)
        out.day = int(day)
        return out

    def _interp(self, table: np.ndarray, a: int, b: int, t: float) -> float:
        """Linear interpolation between slot midpoints, wrapping at midnight."""
        x = (t % 24.0) / self.slot_hours - 0.5
        i = math.floor(x)
        f = x - i
        i0 = i % self.slots
        i1 = (i + 1) % self.slots
        return float(table[self.day, i0, a, b]) * (1.0 - f) + float(table[self.day, i1, a, b]) * f

    def travel_time(self, a: int, b: int, t: float) -> float:
        if a == b:
            return 0.0
        return self._interp(self.tt, a, b, t)

    def travel_times(self, a: int, bs: np.ndarray, t: float) -> np.ndarray:
        """travel_time(a, b, t) for every b in `bs` at once: the same formula
        and operation order as _interp, so the values are identical."""
        x = (t % 24.0) / self.slot_hours - 0.5
        i = math.floor(x)
        f = x - i
        i0 = i % self.slots
        i1 = (i + 1) % self.slots
        out = self.tt[self.day, i0, a, bs] * (1.0 - f) + self.tt[self.day, i1, a, bs] * f
        return np.where(bs == a, 0.0, out)

    def energy_factor(self, a: int, b: int, t: float) -> float:
        if a == b:
            return 1.0
        return self._interp(self.ef, a, b, t)

    # ── persistence ──────────────────────────────────────────────────────
    def save(self, path: str) -> None:
        np.savez_compressed(path, dist=self.dist, tt=self.tt, ef=self.ef,
                            slot_hours=self.slot_hours,
                            names=np.array(list(self.names or []), dtype=object))

    @classmethod
    def load(cls, path: str) -> "RoadNetwork":
        z = np.load(path, allow_pickle=True)
        names = [str(x) for x in z["names"]] if "names" in z and len(z["names"]) else None
        return cls(dist=z["dist"], tt=z["tt"], ef=z["ef"],
                   slot_hours=float(z["slot_hours"]), names=names, source=path)


def shortest_path_closure(m: np.ndarray) -> np.ndarray:
    """Floyd-Warshall: m[i, j] becomes the cheapest way from i to j through
    any intermediate nodes, so the triangle inequality holds."""
    m = np.array(m, dtype=np.float64)
    np.fill_diagonal(m, 0.0)
    for k in range(m.shape[0]):
        np.minimum(m, m[:, k:k + 1] + m[k:k + 1, :], out=m)
    return m


def make_fifo(tt: np.ndarray, slot_hours: float) -> np.ndarray:
    """Raise travel times where needed so that, between consecutive slot
    midpoints, travel time never falls faster than the clock moves (then
    leaving later never arrives earlier). Two passes around the day handle
    the wrap at midnight."""
    tt = tt.copy()
    slots = tt.shape[1]
    floor_drop = 0.95 * slot_hours
    for _ in range(2):
        for s in range(slots):
            nxt = (s + 1) % slots
            np.maximum(tt[:, nxt], tt[:, s] - floor_drop, out=tt[:, nxt])
    return tt


def congestion_profile(rng: np.random.Generator, slots: int = SLOTS_PER_DAY,
                       slot_hours: float = SLOT_HOURS) -> np.ndarray:
    """Share of free-flow speed over one day (1 = free flow): a morning and an
    evening rush whose timing and depth vary from day to day, faster at night."""
    h = (np.arange(slots) + 0.5) * slot_hours
    am_mid, pm_mid = 9.0 + rng.uniform(-0.6, 0.6), 18.5 + rng.uniform(-0.6, 0.6)
    am_depth, pm_depth = rng.uniform(0.40, 0.60), rng.uniform(0.45, 0.65)
    day_level = rng.uniform(0.05, 0.15)               # general daytime slowdown
    prof = np.ones(slots)
    prof -= am_depth * np.exp(-0.5 * ((h - am_mid) / 1.1) ** 2)
    prof -= pm_depth * np.exp(-0.5 * ((h - pm_mid) / 1.3) ** 2)
    daytime = (h > 7.0) & (h < 22.0)
    prof[daytime] -= day_level
    prof[h < 5.0] += 0.10                             # empty roads at night
    return np.clip(prof, 0.25, 1.15)


def synthetic_network(world, days: int = 4, seed: int = 0, detour=(1.15, 1.45),
                      free_flow_ratio: float = 1.25, aero_share: float = 0.3,
                      stop_go: float = 0.3) -> RoadNetwork:
    """Traffic tables for `world` without SUMO (phase 2):
      * road distance = straight line x a detour factor per pair (1.15-1.45)
      * free-flow speed = free_flow_ratio x world.speed (world.speed is the
        all-day average the map was set up with)
      * speed share over the day from congestion_profile(), applied to each
        pair with its own sensitivity (arterials vs side streets)
      * energy factor relative to consumption at world.speed:
        (1 - a) + a (v / v_ref)^2  (aerodynamic share a)
        + stop_go x (1 - speed share)  (stop-and-go losses in congestion)
    Deterministic for a given (world, days, seed)."""
    rng = np.random.default_rng([seed, 4242])
    base = world.euclid_matrix if world.euclid_matrix is not None else world.distance_matrix
    euclid = np.asarray(base, dtype=np.float64)
    n = euclid.shape[0]
    upper = rng.uniform(detour[0], detour[1], size=(n, n))
    factor = np.triu(upper, 1)
    factor = factor + factor.T + np.eye(n)
    dist = shortest_path_closure(euclid * factor)
    sens = rng.uniform(0.7, 1.3, size=(n, n))
    sens = (np.triu(sens, 1) + np.triu(sens, 1).T) / 1.0 + np.eye(n)
    v_ref = world.speed
    v_free = free_flow_ratio * v_ref
    names = [node.name for node in world.all_nodes]
    core = _rust_synthetic()
    if core is not None:
        profs = np.array([congestion_profile(rng) for _ in range(days)], dtype=np.float64)
        f = lambda a: np.ascontiguousarray(a, dtype=np.float64).tobytes()
        out = core.synthetic_tables(f(euclid * factor), f(sens), f(profs), n, days, SLOTS_PER_DAY,
                                    float(v_free), float(v_ref), float(aero_share), float(stop_go),
                                    float(SLOT_HOURS))
        sq = (n, n)
        full = (days, SLOTS_PER_DAY, n, n)
        a = [np.frombuffer(b, dtype=np.float64) for b in out]
        return RoadNetwork._prepared(a[0].reshape(sq), a[1].reshape(full), a[2].reshape(full),
                                     a[3].reshape(sq), a[4].reshape(sq), a[5].reshape(sq),
                                     a[6].reshape(sq), names=names, source="synthetic")
    tt = np.zeros((days, SLOTS_PER_DAY, n, n))
    ef = np.ones((days, SLOTS_PER_DAY, n, n))
    for d in range(days):
        prof = congestion_profile(rng)                     # (slots,)
        share = 1.0 - sens[None] * (1.0 - prof[:, None, None])
        share = np.clip(share, 0.2, 1.2)
        v = v_free * share                                  # (slots, n, n)
        with np.errstate(divide="ignore", invalid="ignore"):
            tt[d] = np.where(dist[None] > 0, dist[None] / v, 0.0)
        ef[d] = ((1.0 - aero_share) + aero_share * (v / v_ref) ** 2
                 + stop_go * np.clip(1.0 - share, 0.0, None))
    idx = np.arange(n)
    ef[:, :, idx, idx] = 1.0
    return RoadNetwork(dist=dist, tt=tt, ef=ef, names=names, source="synthetic")
