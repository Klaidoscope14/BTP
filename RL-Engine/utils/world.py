"""
World (map) definition for the fixed-order EVRP.

A World holds:
  - a depot, N customers and M charging stations on a 2D plane
  - a pre-computed distance matrix between ALL nodes (the graph is fully known)
  - a 24-hour price schedule for each station (one price per hour)
  - the customer visit order — a subset of the customers, in the exact order
    they must be visited (supplied by the user, or sampled for training)

Worlds come from three places:
  - generate_world(...)        random synthetic map (for experiments)
  - load_world("map.json")     a map + visit order supplied by the user
  - with_visit_order(w, [...]) the same map with a different visit order

JSON format accepted by load_world / world_from_dict:

    {
      "depot":     {"name": "Depot", "x": 0, "y": 0},
      "customers": [{"name": "C01", "x": 12.5, "y": -3.0,
                     "window": [8.0, 20.5],            # optional time window
                     "demand": 120}, ...],             # optional load (kg)

      "stations":  [{"name": "S1", "x": 20, "y": 5,
                     "prices": [24 hourly $/kWh values]}, ...],
      "visit_order": ["C07", "C02", "C11"],      # names (or 0-based indices)
      "price_seed": 7,                           # optional: used for stations
                                                 #   that have no "prices"
      "params": {"battery_capacity": 100, ...}   # optional, see WORLD_PARAMS
    }

Time windows: "window": [earliest, latest] in hours since 00:00 of day 0
(the vehicle leaves the depot at params.start_time, 06:00 by default; day 2
noon is 36.0). Arriving before `earliest` means waiting; arriving after
`latest` is late (penalised by the env). Customers without a window can be
served at any time.

Physics (Track 3; the defaults switch all of it off):
  - load-dependent energy: the vehicle leaves carrying every remaining
    customer's "demand"; consumption per unit distance is multiplied by
    1 + load_factor * load / payload_capacity
  - speed-dependent energy: multiplied by
    (1 - aero_share) + aero_share * (speed / speed_ref)^2
  - non-linear charging: full charge_rate below taper_soc * capacity, then
    falling linearly to taper_end_rate * charge_rate at a full battery
  - service_time: hours spent at each customer (starts when the window opens)
CITY_PARAMS is a realistic preset (km, hours, $); see PLAN.md, Track 3.
"""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass, field, replace
from typing import List, Optional, Sequence, Union

import numpy as np

# Vehicle / cost constants and their defaults. Any of these can be overridden
# through the "params" block of a JSON map.
WORLD_PARAMS = {
    "battery_capacity": 100.0,       # kWh
    "consumption_per_dist": 0.6,     # kWh per distance unit
    "charge_rate": 40.0,             # kWh per hour
    "speed": 1.5,                    # distance units per hour
    "distance_cost_per_unit": 0.03,  # $ per distance unit (wear and tear)
    "start_time": 6.0,               # hour of day the vehicle leaves the depot
    # physics (Track 3); these defaults reproduce the original model exactly
    "payload_capacity": 1000.0,      # kg the vehicle can carry
    "load_factor": 0.0,              # extra consumption at full payload (0.25 = +25%)
    "aero_share": 0.0,               # share of consumption that grows with speed^2
    "speed_ref": 0.0,                # speed consumption_per_dist was measured at (0 = speed)
    "taper_soc": 1.0,                # charging slows down above this state of charge
    "taper_end_rate": 1.0,           # charge rate at a full battery, as a share of charge_rate
    "service_time": 0.0,             # hours spent at each customer (unloading)
    "unit": "u",                     # distance unit shown in logs ("km" for city maps)
}
STRING_PARAMS = ("unit",)

# Realistic city scenario (Track 3): 1 distance unit = 1 km, time in hours, $.
# A small electric delivery van in a city about 24 km across.
CITY_PARAMS = {
    "battery_capacity": 40.0,        # kWh usable
    "consumption_per_dist": 0.22,    # kWh/km, empty, at speed_ref
    "charge_rate": 50.0,             # kW (DC fast charger)
    "speed": 35.0,                   # km/h, city average including stops at lights
    "distance_cost_per_unit": 0.06,  # $/km (EV van maintenance, tyres)
    "start_time": 6.0,
    "payload_capacity": 800.0,       # kg
    "load_factor": 0.25,             # +25% consumption with a full payload
    "taper_soc": 0.8,                # DC charging slows down above 80% ...
    "taper_end_rate": 0.3,           # ... to 30% of full power at 100%
    "service_time": 0.1,             # 6 minutes per delivery
    "unit": "km",
}
CITY_GRID = 12.0                     # random city maps: customers within +-12 km
CITY_DEMAND = (5.0, 45.0)            # kg per customer
# Random delivery windows for one working day (EVRPEnv kwargs): the deadline
# is 0.25-1.5 h after a feasible reference arrival and the window is 1-4 h
# wide (delivery slots); tw_obs_scale sets how the observation squashes slack
# and waiting hours, so hour-long differences stay visible to the model.
CITY_WINDOWS = {"tw_slack": (0.25, 1.5), "tw_width": (1.0, 4.0)}
CITY_TW_OBS_SCALE = 2.0


def random_map_physics(city: bool = False, demand_range: Optional[str] = None,
                       world_params: Optional[str] = None) -> dict:
    """EVRPEnv kwargs for random maps from command-line strings (train.py and
    evaluate.py): --city (the CITY_PARAMS van, CITY_DEMAND), --demand-range
    "lo,hi" and --world-params '{"load_factor": 0.3}' (applied on top)."""
    out = {}
    params = dict(CITY_PARAMS) if city else {}
    if world_params:
        extra = json.loads(world_params)
        unknown = set(extra) - set(WORLD_PARAMS)
        if unknown:
            raise ValueError(f"Unknown world params: {sorted(unknown)}")
        params.update({k: (str(v) if k in STRING_PARAMS else float(v))
                       for k, v in extra.items()})
    if params:
        out["world_params"] = params
    if demand_range:
        out["demand_range"] = [float(x) for x in demand_range.split(",")]
    elif city:
        out["demand_range"] = list(CITY_DEMAND)
    return out
PHYSICS_PARAMS = ("payload_capacity", "load_factor", "aero_share", "speed_ref",
                  "taper_soc", "taper_end_rate", "service_time", "unit")
DEFAULT_PRICE_MIN = 0.06
DEFAULT_PRICE_MAX = 0.40


@dataclass
class Node:
    name: str
    x: float
    y: float
    kind: str          # 'depot' | 'customer' | 'station'
    index: int = -1    # position in the global node list (set by World)


@dataclass
class World:
    depot: Node
    customers: List[Node]
    stations: List[Node]
    visit_order: List[int]            # indices into self.customers
    distance_matrix: np.ndarray       # shape (total_nodes, total_nodes)
    price_schedule: np.ndarray        # shape (num_stations, 24)
    all_nodes: List[Node] = field(default_factory=list)
    # (num_customers, 2) [earliest, latest] per customer, or None (no windows)
    windows: Optional[np.ndarray] = None
    # (num_customers,) load delivered to each customer, or None (all zero)
    demands: Optional[np.ndarray] = None
    # Track 4: road network with time-dependent travel (utils.traffic.RoadNetwork),
    # or None for straight lines at constant speed (the original model).
    # With a network, distance_matrix holds ROAD distances and euclid_matrix
    # the straight-line ones.
    network: Optional[object] = None
    euclid_matrix: Optional[np.ndarray] = None

    battery_capacity: float = WORLD_PARAMS["battery_capacity"]
    consumption_per_dist: float = WORLD_PARAMS["consumption_per_dist"]
    charge_rate: float = WORLD_PARAMS["charge_rate"]
    speed: float = WORLD_PARAMS["speed"]
    distance_cost_per_unit: float = WORLD_PARAMS["distance_cost_per_unit"]
    start_time: float = WORLD_PARAMS["start_time"]
    payload_capacity: float = WORLD_PARAMS["payload_capacity"]
    load_factor: float = WORLD_PARAMS["load_factor"]
    aero_share: float = WORLD_PARAMS["aero_share"]
    speed_ref: float = WORLD_PARAMS["speed_ref"]
    taper_soc: float = WORLD_PARAMS["taper_soc"]
    taper_end_rate: float = WORLD_PARAMS["taper_end_rate"]
    service_time: float = WORLD_PARAMS["service_time"]
    unit: str = WORLD_PARAMS["unit"]
    price_min: float = DEFAULT_PRICE_MIN
    price_max: float = DEFAULT_PRICE_MAX

    @property
    def num_customers(self):
        return len(self.customers)

    @property
    def num_stations(self):
        return len(self.stations)

    @property
    def num_nodes(self):
        return len(self.all_nodes)

    @property
    def ordered_customers(self) -> List[Node]:
        return [self.customers[i] for i in self.visit_order]

    def dist(self, a: int, b: int) -> float:
        return float(self.distance_matrix[a, b])

    def price_at(self, station_idx: int, t: float) -> float:
        hour = int(t % 24.0) % 24
        return float(self.price_schedule[station_idx, hour])

    def station_global_index(self, station_local: int) -> int:
        return self.stations[station_local].index

    def station_local_index(self, global_idx: int) -> int:
        return global_idx - 1 - self.num_customers

    def battery_range(self) -> float:
        return self.battery_capacity / self.consumption_per_dist

    def energy_for_dist(self, d: float) -> float:
        """Energy for distance d at the base rate (no load, reference speed).
        Legs of a route use leg_rates() instead."""
        return d * self.consumption_per_dist

    # ── physics (Track 3) ────────────────────────────────────────────────
    def demand(self, customer: int) -> float:
        return 0.0 if self.demands is None else float(self.demands[customer])

    def speed_factor(self, speed: Optional[float] = None) -> float:
        """Consumption multiplier for driving at `speed` (default: the
        vehicle's speed). Exactly 1.0 when aero_share is 0 or speed is the
        reference speed."""
        v = self.speed if speed is None else speed
        ref = self.speed_ref if self.speed_ref > 0 else self.speed
        if self.aero_share == 0.0 or v == ref:
            return 1.0
        return (1.0 - self.aero_share) + self.aero_share * (v / ref) ** 2

    def load_factor_at(self, load: float) -> float:
        """Consumption multiplier when carrying `load` (exactly 1.0 when
        load_factor is 0 or the vehicle is empty)."""
        if self.load_factor == 0.0 or load == 0.0:
            return 1.0
        return 1.0 + self.load_factor * load / self.payload_capacity

    def leg_loads(self) -> List[float]:
        """Load carried on each leg of the route: leg j ends at the j-th
        customer of the visit order (the last leg is the return to the depot,
        empty). The vehicle leaves the depot with every customer's demand."""
        dem = [self.demand(i) for i in self.visit_order]
        loads, left = [], float(sum(dem))
        for d in dem:
            loads.append(left)
            left -= d
        loads.append(0.0)
        return loads

    def leg_rates(self) -> List[float]:
        """kWh per distance unit on each leg of the route (see leg_loads).
        Exactly consumption_per_dist on every leg when the physics is off.
        With a road network the speed effect comes from its energy factors
        instead (they vary with traffic), so speed_factor is not applied."""
        fs = self.speed_factor() if self.network is None else 1.0
        out = []
        for load in self.leg_loads():
            f = self.load_factor_at(load) * fs
            out.append(self.consumption_per_dist if f == 1.0 else self.consumption_per_dist * f)
        return out

    # ── travel (Track 4): one interface for straight lines and roads ─────
    def travel_time(self, a: int, b: int, t: float) -> float:
        """Hours to drive a -> b leaving at time t."""
        if self.network is None:
            return self.dist(a, b) / self.speed
        return self.network.travel_time(a, b, t)

    def min_travel_time(self, a: int, b: int) -> float:
        """Fastest a -> b over the whole day (bounds, tightened deadlines)."""
        if self.network is None:
            return self.dist(a, b) / self.speed
        return float(self.network.tmin[a, b])

    def energy_factor(self, a: int, b: int, t: float) -> float:
        """Multiplier on distance x leg rate for a -> b leaving at time t."""
        if self.network is None:
            return 1.0
        return self.network.energy_factor(a, b, t)

    def energy_factor_max(self, a: int, b: int) -> float:
        """Largest factor over the day (safe mask, charge targets)."""
        return 1.0 if self.network is None else float(self.network.fmax[a, b])

    def energy_factor_min(self, a: int, b: int) -> float:
        """Smallest factor over the day."""
        return 1.0 if self.network is None else float(self.network.fmin[a, b])

    def min_energy_dist(self, a: int, b: int) -> float:
        """Lower bound on distance x energy factor for ANY path a -> b over
        the day (multiply by a leg rate for kWh): the solver's bound."""
        if self.network is None:
            return self.dist(a, b)
        return float(self.network.emin_dist[a, b])

    @property
    def has_taper(self) -> bool:
        return self.taper_soc < 1.0 and self.taper_end_rate < 1.0

    def charge_time(self, energy: float, start: float = 0.0) -> float:
        """Hours to add `energy` kWh to a battery holding `start` kWh.
        Full charge_rate below the knee (taper_soc * capacity), then a rate
        falling linearly to taper_end_rate * charge_rate at a full battery;
        above the knee the time is the closed-form integral of 1 / rate."""
        rate = self.charge_rate
        if not self.has_taper:
            return energy / rate
        cap = self.battery_capacity
        knee = self.taper_soc * cap
        end = start + energy
        t = 0.0
        if start < knee:
            t += (min(end, knee) - start) / rate
        if end > knee:
            x0 = max(start, knee)
            k = (1.0 - self.taper_end_rate) / (cap - knee)
            t += math.log((1.0 - k * (x0 - knee)) / (1.0 - k * (end - knee))) / (rate * k)
        return t

    @property
    def has_windows(self) -> bool:
        return self.windows is not None and bool(np.isfinite(self.windows[:, 1]).any())

    def window(self, customer: int) -> tuple:
        """(earliest, latest) for a customer index; (0, inf) if it has none."""
        if self.windows is None:
            return 0.0, float("inf")
        e, l = self.windows[customer]
        return float(e), float(l)

    def avg_price(self) -> float:
        return float(self.price_schedule.mean())

    def validate(self) -> None:
        """Raise ValueError if some leg can't be driven even on a full battery
        and with the best possible station detour."""
        if not 0.0 < self.taper_soc <= 1.0 or not 0.0 < self.taper_end_rate <= 1.0:
            raise ValueError("taper_soc and taper_end_rate must be in (0, 1]")
        load = sum(self.demand(i) for i in self.visit_order)
        if load > self.payload_capacity + 1e-9:
            raise ValueError(f"The visit order carries {load:g} of demand but the "
                             f"payload capacity is {self.payload_capacity:g}.")
        seq = ([self.depot.index] + [self.customers[i].index for i in self.visit_order]
               + [self.depot.index])
        def e(x, y, rate):       # worst case over the day with a road network
            if self.network is None:
                return self.dist(x, y) * rate
            return self.dist(x, y) * rate * self.energy_factor_max(x, y)

        for (a, b), rate in zip(zip(seq, seq[1:]), self.leg_rates()):
            if e(a, b, rate) <= self.battery_capacity:
                continue
            ok = any(
                e(a, s.index, rate) <= self.battery_capacity
                and e(s.index, b, rate) <= self.battery_capacity
                for s in self.stations
            )
            if not ok:
                raise ValueError(
                    f"Leg {self.all_nodes[a].name} -> {self.all_nodes[b].name} "
                    f"({self.dist(a, b):.1f} units) is longer than the battery "
                    f"range ({self.battery_range():.1f}) and no station bridges it."
                )


# ──────────────────────────────────────────────────────────────────────────
# Construction helpers
# ──────────────────────────────────────────────────────────────────────────

def _build_world(depot, customers, stations, visit_order, price_schedule,
                 params: Optional[dict] = None, windows=None, demands=None) -> World:
    all_nodes = [depot] + customers + stations
    for i, node in enumerate(all_nodes):
        node.index = i

    n = len(all_nodes)
    dist_mat = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            d = math.hypot(all_nodes[i].x - all_nodes[j].x,
                           all_nodes[i].y - all_nodes[j].y)
            dist_mat[i, j] = dist_mat[j, i] = d

    p = dict(WORLD_PARAMS)
    if params:
        unknown = set(params) - set(WORLD_PARAMS)
        if unknown:
            raise ValueError(f"Unknown world params: {sorted(unknown)}")
        p.update({k: (str(v) if k in STRING_PARAMS else float(v))
                  for k, v in params.items()})

    price_schedule = np.asarray(price_schedule, dtype=np.float32)
    return World(
        depot=depot, customers=customers, stations=stations,
        visit_order=list(visit_order), distance_matrix=dist_mat,
        price_schedule=price_schedule, all_nodes=all_nodes,
        price_min=min(DEFAULT_PRICE_MIN, float(price_schedule.min())),
        price_max=max(DEFAULT_PRICE_MAX, float(price_schedule.max())),
        windows=None if windows is None else np.asarray(windows, dtype=np.float64),
        demands=None if demands is None else np.asarray(demands, dtype=np.float64),
        **p,
    )


def random_price_schedule(num_stations: int, seed: Optional[int] = None) -> np.ndarray:
    """Random hourly step-function prices, one row per station."""
    np_rng = np.random.RandomState(seed)
    sched = np_rng.uniform(DEFAULT_PRICE_MIN, DEFAULT_PRICE_MAX,
                           size=(num_stations, 24))
    return np.round(sched, 3).astype(np.float32)


def generate_world(
    num_customers: int = 10,
    num_stations: int = 6,
    grid_size: float = 40.0,
    num_visit: Optional[int] = None,
    seed: Optional[int] = None,
    battery_capacity: float = WORLD_PARAMS["battery_capacity"],
    consumption_per_dist: float = WORLD_PARAMS["consumption_per_dist"],
    demand_range: Optional[Sequence[float]] = None,
    params: Optional[dict] = None,
) -> World:
    """Random synthetic map with a random visit order over `num_visit` customers.
    demand_range=(lo, hi) also draws a demand per customer (Track 3), scaled
    down if the visited customers would exceed the payload; `params` overrides
    any other WORLD_PARAMS (e.g. load_factor, taper_soc)."""
    rng = random.Random(seed)
    if num_visit is None:
        num_visit = num_customers

    depot = Node("Depot", 0.0, 0.0, "depot")
    customers = [
        Node(f"C{i+1:02d}", round(rng.uniform(-grid_size, grid_size), 1),
             round(rng.uniform(-grid_size, grid_size), 1), "customer")
        for i in range(num_customers)
    ]
    stations = []
    for i in range(num_stations):
        angle = 2 * math.pi * i / num_stations + rng.uniform(-0.4, 0.4)
        r = rng.uniform(grid_size * 0.25, grid_size * 0.75)
        stations.append(Node(f"S{i+1}", round(r * math.cos(angle), 1),
                             round(r * math.sin(angle), 1), "station"))

    visit_order = rng.sample(range(num_customers), num_visit)
    rng.shuffle(visit_order)

    p = {"battery_capacity": battery_capacity, "consumption_per_dist": consumption_per_dist,
         **(params or {})}
    demands = None
    if demand_range is not None:
        # separate stream, so maps without demands are unchanged
        drng = np.random.default_rng([seed if seed is not None else 0, 7])
        demands = drng.uniform(demand_range[0], demand_range[1], num_customers)
        cap = float(p.get("payload_capacity", WORLD_PARAMS["payload_capacity"]))
        total = demands[visit_order].sum()
        if total > cap:
            demands *= cap / total
        demands = np.round(demands, 1)
        while demands[visit_order].sum() > cap:      # rounding up can overshoot
            demands[visit_order] = np.floor(demands[visit_order] * 0.999 * 10) / 10

    return _build_world(
        depot, customers, stations, visit_order,
        random_price_schedule(num_stations, seed),
        params=p, demands=demands,
    )


def _resolve_order(customers: List[Node], order: Sequence[Union[str, int]]) -> List[int]:
    names = {c.name: i for i, c in enumerate(customers)}
    out = []
    for item in order:
        if isinstance(item, str):
            if item not in names:
                raise ValueError(f"Unknown customer '{item}' in visit order. "
                                 f"Known: {', '.join(names)}")
            out.append(names[item])
        else:
            i = int(item)
            if not 0 <= i < len(customers):
                raise ValueError(f"Customer index {i} out of range 0..{len(customers)-1}")
            out.append(i)
    if len(set(out)) != len(out):
        raise ValueError("Visit order lists the same customer more than once.")
    if not out:
        raise ValueError("Visit order is empty.")
    return out


def with_visit_order(world: World, order: Sequence[Union[str, int]]) -> World:
    """Same map, new visit order (customer names or 0-based indices)."""
    w = replace(world, visit_order=_resolve_order(world.customers, order))
    w.validate()
    return w


def world_from_dict(spec: dict, visit_order: Optional[Sequence] = None,
                    base_dir: str = ".") -> World:
    """Build a World from a user spec (see module docstring for the format).
    "network": "<file>.npz" (relative to base_dir) attaches road traffic tables."""
    def node(d, kind, default_name):
        return Node(str(d.get("name", default_name)), float(d["x"]), float(d["y"]), kind)

    depot = node(spec.get("depot", {"x": 0.0, "y": 0.0}), "depot", "Depot")
    customers = [node(c, "customer", f"C{i+1:02d}")
                 for i, c in enumerate(spec["customers"])]
    station_specs = spec["stations"]
    stations = [node(s, "station", f"S{i+1}") for i, s in enumerate(station_specs)]
    if not customers or not stations:
        raise ValueError("A map needs at least one customer and one station.")

    fallback = random_price_schedule(len(stations), spec.get("price_seed", 0))
    prices = []
    for i, s in enumerate(station_specs):
        if "prices" in s:
            row = [float(v) for v in s["prices"]]
            if len(row) != 24:
                raise ValueError(f"Station {stations[i].name}: 'prices' needs 24 "
                                 f"hourly values, got {len(row)}")
            prices.append(row)
        else:
            prices.append(fallback[i].tolist())

    demands = None
    if any("demand" in c for c in spec["customers"]):
        demands = [float(c.get("demand", 0.0)) for c in spec["customers"]]
        if min(demands) < 0:
            raise ValueError("Customer demands must be >= 0")

    windows = None
    if any("window" in c for c in spec["customers"]):
        windows = []
        for c, cs in zip(customers, spec["customers"]):
            e, l = cs.get("window", [0.0, float("inf")])
            if float(l) < float(e):
                raise ValueError(f"Customer {c.name}: window ends before it starts")
            windows.append([float(e), float(l)])

    order_spec = visit_order if visit_order is not None else spec.get(
        "visit_order", [c.name for c in customers])
    order = _resolve_order(customers, order_spec)

    w = _build_world(depot, customers, stations, order, prices, spec.get("params"),
                     windows, demands)
    if spec.get("network"):
        from utils.traffic import RoadNetwork
        w = with_network(w, RoadNetwork.load(os.path.join(base_dir, spec["network"])))
    w.validate()
    return w


def load_world(path: str, visit_order: Optional[Sequence] = None) -> World:
    with open(path) as f:
        return world_from_dict(json.load(f), visit_order,
                               base_dir=os.path.dirname(os.path.abspath(path)))


def with_network(world: World, network) -> World:
    """Same map on a road network: road distances, time-dependent travel."""
    if network.dist.shape != world.distance_matrix.shape:
        raise ValueError("network tables do not match the map's nodes")
    if network.names and list(network.names) != [n.name for n in world.all_nodes]:
        raise ValueError("network node names do not match the map's nodes")
    euclid = world.euclid_matrix if world.euclid_matrix is not None else world.distance_matrix
    return replace(world, network=network, euclid_matrix=euclid,
                   distance_matrix=np.asarray(network.dist, dtype=np.float32))


def without_network(world: World) -> World:
    """Same map with straight lines at constant speed again."""
    if world.network is None:
        return world
    return replace(world, network=None, distance_matrix=world.euclid_matrix,
                   euclid_matrix=None)


def with_day(world: World, day: int) -> World:
    """Same map and network, traffic of simulated day `day`."""
    if world.network is None:
        return world
    return replace(world, network=world.network.with_day(day))


def with_windows(world: World, windows) -> World:
    """Same map, new time windows ((num_customers, 2) array, or None)."""
    return replace(world, windows=None if windows is None
                   else np.asarray(windows, dtype=np.float64))


def world_to_dict(world: World) -> dict:
    customers = []
    for i, c in enumerate(world.customers):
        d = {"name": c.name, "x": c.x, "y": c.y}
        e, l = world.window(i)
        if np.isfinite(l):
            d["window"] = [round(e, 2), round(l, 2)]
        if world.demands is not None:
            d["demand"] = float(world.demands[i])
        customers.append(d)
    return {
        "depot": {"name": world.depot.name, "x": world.depot.x, "y": world.depot.y},
        "customers": customers,
        "stations": [{"name": s.name, "x": s.x, "y": s.y,
                      "prices": [round(float(p), 3) for p in world.price_schedule[i]]}
                     for i, s in enumerate(world.stations)],
        "visit_order": [world.customers[i].name for i in world.visit_order],
        **({"network": world.network.source}
           if world.network is not None and world.network.source not in ("", "synthetic") else {}),
        # physics params only when switched on, so older map files stay unchanged
        "params": {k: getattr(world, k) for k in WORLD_PARAMS
                   if k not in PHYSICS_PARAMS or getattr(world, k) != WORLD_PARAMS[k]},
    }


def save_world(world: World, path: str) -> None:
    with open(path, "w") as f:
        json.dump(world_to_dict(world), f, indent=2)


def permute_stations(world: World, order: Sequence[int]) -> World:
    """Same map with its stations listed in a different order: station i of
    the result is station order[i] of `world`. A station-order-independent
    agent must make the same decisions (up to relabelling) on both."""
    if sorted(order) != list(range(world.num_stations)):
        raise ValueError("order must be a permutation of the station indices")
    spec = world_to_dict(world)
    spec["stations"] = [spec["stations"][i] for i in order]
    return world_from_dict(spec)
