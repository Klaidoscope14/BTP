"""
Fixed-Order EVRP Gymnasium Environment
=======================================
The customer visit order is fixed (given by the user). The graph — node
positions, distances and every station's 24-hour price schedule — is fully
known. At each step the agent decides how to drive the next leg:

  * go directly to the next mandatory stop, or
  * detour to charging station k and charge up to a chosen level, then
    continue to the next stop (partial charging).

Action space: Discrete(1 + M * L)
  0                    = go directly to the next mandatory stop
  1 + k * L + l        = detour to station k, charge to level l
                         (k in 0..M-1, l in 0..L-1)

Charge levels (`charge_levels`, default (0.0, 0.25, 0.5, 0.75, 1.0)) are
target battery levels as a fraction of capacity, on leaving the station.
The target is never below "just enough": the battery needed to reach the next
stop and still be able to finish the route. So level 0.0 means "charge the
minimum", and 1.0 means "charge to full". A level the vehicle already has
(nothing to charge) is masked out.

One step = one leg (current position -> next mandatory stop, optionally via a
station). An episode has len(visit_order) + 1 steps: one per customer plus
the return to the depot (the depot is always the last mandatory stop).

Observation: the whole graph and the whole visit order are known, and with
graph_obs=True (default) the agent sees them — the map layout (vehicle and
station positions), the next `route_horizon` legs one by one, and for every
station a summary over ALL remaining legs (best detour, how far ahead, the
price when it would get there, energy to reach it). Its size depends only
on the number of stations, so routes of any length work. graph_obs=False
gives the older, shorter observation (next two legs only) that models
trained before this option need.

Time windows (optional): customer j may have a window [earliest, latest]
(absolute hours; the vehicle leaves at 06:00 on day 0). Arriving early means
waiting until `earliest`. Arriving after `latest` is late and costs
    late_penalty_fixed + late_penalty_per_hour * hours_late.
The action mask keeps only actions that reach the next stop on time — with
"on time" tightened by the deadlines of the stops after it — whenever any
such action exists, so the vehicle is late only when it can't be avoided.
`time_windows` picks where windows come from: "map" (the user's JSON),
"random" (new feasible windows each episode, with probability `tw_prob`) or
"off" (ignore windows).

Reward = -(distance cost + charging cost + lateness penalty) of the leg, i.e.
the episode return is exactly  completion_bonus - objective  when the route
is completed, so maximising reward is the same as minimising the objective
reported by evaluate.py (= total cost when there are no time windows).
Running out of battery ends the episode with a penalty larger than the cost
of any feasible completion.

Where worlds come from (checked in this order on every reset):
  1. fixed_world + randomize_order=False -> exactly that map and order
  2. fixed_world + randomize_order=True  -> that map, a new random subset and
                                            order of its customers each episode
  3. world_seed_pool                     -> random maps, cycling through the
                                            given seeds (used for eval/test)
  4. randomize_world=True                -> a fresh random map each episode,
                                            seed drawn from TRAIN_SEED_RANGE
  5. otherwise                           -> one random map from `seed`
"""

from __future__ import annotations

from typing import List, NamedTuple, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from utils.traffic import synthetic_network
from utils.world import (World, generate_world, with_day, with_network, with_visit_order,
                         without_network)

# Random-map seeds are split so training never sees evaluation/test maps.
TRAIN_SEED_RANGE = (0, 1_000_000)
EVAL_SEED_START = 2_000_000    # EvalCallback during training
TEST_SEED_START = 3_000_000    # evaluate.py
VAL_SEED_START = 4_000_000     # evaluate.py --validation (model selection)
DENSITY_SEED_START = 5_000_000  # benchmarks/density.py (its own routes, Track 5)

DEFAULT_CHARGE_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
DEFAULT_ROUTE_HORIZON = 5
EPS = 1e-6


# physics_obs=True (Track 3): extra inputs, appended to the global part
PHYSICS_GLOBAL = 7      # load, extra consumption, taper knee, taper end rate,
                        # time to charge to full, service time, service still to do
PHYSICS_ROW = 1         # per station: time to charge "just enough" there


def station_encoder_layout(price_lookahead: int = 4, route_horizon: int = DEFAULT_ROUTE_HORIZON,
                           max_stations: int = 12, physics: bool = False,
                           lambda_obs: bool = False) -> dict:
    """Observation layout when station_encoder=True:
        [ global (global_dim) | slot_0 (row_dim) | ... | slot_{slots-1} (row_dim) ]
    global  = the 11 base values, vehicle (x, y), next `route_horizon` legs (2 each),
              route-wide cheapest-price summary (4)
    each row = current price, arrival price, next K hourly prices, detour,
              "just enough" charge, valid, station (x, y), reach price, reach legs
              ahead, reach detour, later price, present (1 = real station, 0 = padding)
    physics=True adds PHYSICS_GLOBAL values to the global part and PHYSICS_ROW
    to each row (before the present flag, which always stays last).
    """
    global_dim = (11 + 2 + 2 * route_horizon + 4 + (PHYSICS_GLOBAL if physics else 0)
                  + (1 if lambda_obs else 0))
    row_dim = 11 + price_lookahead + 1 + (PHYSICS_ROW if physics else 0)
    return {"global_dim": global_dim, "row_dim": row_dim, "slots": max_stations,
            "obs_dim": global_dim + max_stations * row_dim}


def env_kwargs_from_config(cfg: dict) -> dict:
    """EVRPEnv settings stored in a model's train_config.json. Models trained
    before the whole-graph observation existed have no "graph_obs" key; they
    get graph_obs=False so they still see the observation they were trained on."""
    ek = dict(cfg.get("env_kwargs", {}))
    ek.setdefault("price_lookahead", cfg.get("lookahead", 4))
    ek.setdefault("charge_levels", cfg.get("charge_levels", list(DEFAULT_CHARGE_LEVELS)))
    if cfg:
        ek.setdefault("graph_obs", False)
        ek.setdefault("clamp_to_finish", False)    # older models charged up to full
        if ek["graph_obs"]:
            ek.setdefault("graph_version", 1)      # v3 models predate version 2
    return ek


def _squash(x: float, scale: float) -> float:
    """Map [0, inf) to [0, 1) smoothly, without the hard clip losing information."""
    x = max(0.0, x)
    return x / (x + scale)


class Leg(NamedTuple):
    """Result of driving one leg with one action (see EVRPEnv.simulate)."""
    station: Optional[int]       # local station index, or None for direct
    target: int                  # global index of the mandatory stop reached
    distance: float
    distance_cost: float
    energy_charged: float
    charge_price: float
    charge_cost: float
    charge_hour: float           # time of arrival at the station (abs hours)
    battery: float               # battery on arrival at `target`
    arrival: float               # time the vehicle reaches `target`
    time: float                  # time it can leave (after waiting for the window and serving)
    late_hours: float = 0.0
    penalty: float = 0.0         # lateness penalty, $
    service_hours: float = 0.0   # time spent serving the customer (in `time`)
    time_cost: float = 0.0       # lambda x hours the leg takes (Track 4), $

    @property
    def cost(self) -> float:
        return self.distance_cost + self.charge_cost

    @property
    def wait(self) -> float:
        """Hours spent waiting for the window to open (service time excluded)."""
        return self.time - self.arrival - self.service_hours

    @property
    def objective(self) -> float:
        return self.cost + self.penalty + self.time_cost


class EVRPEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        num_customers: int = 10,
        num_stations: int = 6,
        num_visit: Optional[int] = None,
        grid_size: float = 40.0,
        seed: Optional[int] = None,
        price_lookahead: int = 4,
        randomize_world: bool = True,
        fixed_world: Optional[World] = None,
        randomize_order: bool = False,
        visit_range: Optional[Tuple[int, int]] = None,
        world_seed_pool: Optional[Sequence[int]] = None,
        completion_bonus: float = 50.0,
        charge_levels: Sequence[float] = DEFAULT_CHARGE_LEVELS,
        time_windows: str = "map",
        tw_prob: float = 1.0,
        tw_slack: Tuple[float, float] = (0.5, 6.0),
        tw_width: Tuple[float, float] = (4.0, 16.0),
        tw_obs_scale: float = 12.0,
        late_penalty_fixed: float = 5.0,
        late_penalty_per_hour: float = 2.0,
        graph_obs: bool = True,
        route_horizon: int = DEFAULT_ROUTE_HORIZON,
        graph_version: int = 2,
        clamp_to_finish: bool = True,
        max_stations: Optional[int] = None,
        station_encoder: bool = False,
        station_range: Optional[Tuple[int, int]] = None,
        demand_range: Optional[Tuple[float, float]] = None,
        world_params: Optional[dict] = None,
        physics_obs: bool = False,
        traffic: str = "map",
        traffic_days: int = 4,
        time_cost_per_hour: float = 0.0,
        lambda_range: Optional[Tuple[float, float]] = None,
        lambda_obs: bool = False,
        mask_backend: str = "auto",
    ):
        super().__init__()
        # action mask: "rust" (rust/evrp_core MaskEngine, same masks, much
        # faster under traffic), "python" (reference) or "auto" (Rust if built)
        if mask_backend not in ("auto", "rust", "python"):
            raise ValueError("mask_backend must be 'auto', 'rust' or 'python'")
        self.mask_backend = mask_backend
        self._mask_engine = None

        if fixed_world is not None:
            num_customers = fixed_world.num_customers
            num_stations = fixed_world.num_stations
        self.num_customers = num_customers
        self.num_stations = num_stations
        self.num_visit = num_visit or num_customers
        self.grid_size = grid_size
        self.base_seed = seed
        self.price_lookahead = price_lookahead
        self.randomize_world = randomize_world
        self.fixed_world = fixed_world
        self.randomize_order = randomize_order
        # Track 3, random maps only (a fixed map carries its own demands/params):
        # customer demands drawn from demand_range, other WORLD_PARAMS overrides
        self.demand_range = tuple(demand_range) if demand_range else None
        self.world_params = dict(world_params) if world_params else None
        # extra inputs about load, charging speed and service time (v7)
        self.physics_obs = bool(physics_obs)
        # Track 4: road traffic. "map": use the map's road network if it has
        # one; "synthetic": generated traffic tables (utils.traffic, phase 2);
        # "off": straight lines at constant speed. Each episode draws one of
        # the network's simulated days.
        if traffic not in ("map", "synthetic", "off"):
            raise ValueError("traffic must be 'map', 'synthetic' or 'off'")
        self.traffic = traffic
        self.traffic_days = int(traffic_days)
        self._synthetic_net = None
        # cost vs time: objective += lambda x route hours. Fixed lambda, or one
        # drawn per episode from lambda_range (then lambda_obs shows it to the model)
        self.time_cost_per_hour = float(time_cost_per_hour)
        self.lambda_range = tuple(lambda_range) if lambda_range else None
        self.lambda_obs = bool(lambda_obs)
        self.time_cost = self.time_cost_per_hour
        self.visit_range = visit_range
        self.world_seed_pool = list(world_seed_pool) if world_seed_pool else None
        self._pool_pos = 0
        self.completion_bonus = completion_bonus
        if time_windows not in ("map", "random", "off"):
            raise ValueError("time_windows must be 'map', 'random' or 'off'")
        self.time_windows = time_windows
        self.tw_prob = tw_prob
        self.tw_slack = tuple(tw_slack)
        self.tw_width = tuple(tw_width)
        # hours over which the slack/wait inputs saturate (12 = multi-day
        # routes, the original scale; the city scenario uses 2)
        self.tw_obs_scale = float(tw_obs_scale)
        self.late_penalty_fixed = late_penalty_fixed
        self.late_penalty_per_hour = late_penalty_per_hour
        self.graph_obs = bool(graph_obs)
        self.route_horizon = int(route_horizon) if graph_obs else 0
        if graph_version not in (1, 2):
            raise ValueError("graph_version must be 1 or 2")
        self.graph_version = int(graph_version)
        self.clamp_to_finish = bool(clamp_to_finish)
        # station slots: the action space and observation are sized for
        # max_stations; maps with fewer stations leave the extra slots unused
        # (their actions are always masked out)
        self.station_encoder = bool(station_encoder)
        self.station_range = tuple(station_range) if station_range else None
        if self.station_range and not self.station_encoder:
            raise ValueError("station_range (maps with varying station counts) needs station_encoder=True")
        if self.station_encoder and not (self.graph_obs and graph_version == 2):
            raise ValueError("station_encoder=True needs graph_obs=True and graph_version=2")
        hi = self.station_range[1] if self.station_range else num_stations
        self.max_stations = int(max_stations) if max_stations else max(num_stations, hi)
        if self.max_stations < max(num_stations, hi):
            raise ValueError(f"max_stations={self.max_stations} is below the {max(num_stations, hi)} "
                             f"stations this env can produce")
        if not self.station_encoder and self.max_stations != num_stations:
            raise ValueError("padding station slots (max_stations > stations) needs station_encoder=True")

        levels = sorted(float(l) for l in charge_levels)
        if not levels or levels[0] < 0.0 or levels[-1] != 1.0:
            raise ValueError("charge_levels must lie in [0, 1] and include 1.0 (full)")
        self.charge_levels = tuple(levels)
        self.num_levels = len(levels)

        M = self.max_stations
        K = self.price_lookahead
        self.action_space = spaces.Discrete(1 + M * self.num_levels)
        self.obs_dim = 11 + M * (5 + K)
        if self.station_encoder:
            self.layout = station_encoder_layout(K, self.route_horizon, M, self.physics_obs,
                                                 self.lambda_obs)
            self.obs_dim = self.layout["obs_dim"]
        elif self.graph_obs:
            # map layout (2 + 2M) + next H legs (2H) + whole-route station view (4M)
            self.obs_dim += 2 + 2 * M + 2 * self.route_horizon + 4 * M
            if self.graph_version == 2:
                self.obs_dim += 4          # route-wide cheapest-price summary
        if self.physics_obs and not self.station_encoder:
            self.obs_dim += PHYSICS_GLOBAL + PHYSICS_ROW * M
        if self.lambda_obs and not self.station_encoder:
            self.obs_dim += 1
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.obs_dim,), dtype=np.float32
        )

        self.world: Optional[World] = None
        self._base_world: Optional[World] = None
        self._obs_on_reset = True
        self.reset(seed=seed)

    # ------------------------------------------------------------------ #
    # Action encoding
    # ------------------------------------------------------------------ #
    def encode(self, station: int, level: int) -> int:
        return 1 + station * self.num_levels + level

    def decode(self, action: int) -> Tuple[Optional[int], Optional[int]]:
        """action -> (station, level), or (None, None) for 'go direct'."""
        if action == 0:
            return None, None
        return divmod(action - 1, self.num_levels)

    @property
    def full_level(self) -> int:
        return self.num_levels - 1

    def set_visit_range(self, visit_range: Tuple[int, int]) -> None:
        """Change how many customers sampled visit orders have (curriculum)."""
        self.visit_range = tuple(visit_range)

    # ------------------------------------------------------------------ #
    # World selection
    # ------------------------------------------------------------------ #
    def _sample_num_visit(self, n_total: int, rng=None) -> int:
        if self.visit_range is None:
            return min(self.num_visit, n_total)
        rng = rng if rng is not None else self.np_random
        lo, hi = self.visit_range
        lo, hi = max(1, lo), min(hi, n_total)
        lo = min(lo, hi)
        return int(rng.integers(lo, hi + 1))

    def _next_pool_seed(self) -> int:
        s = self.world_seed_pool[self._pool_pos % len(self.world_seed_pool)]
        self._pool_pos += 1
        return s

    def _next_world(self):
        """(world, rng) for the next episode, with its traffic day and lambda."""
        world, rng = self._next_base_world()
        if self.traffic == "off":
            world = without_network(world)
        elif self.traffic == "synthetic":
            if self.fixed_world is not None:
                if self._synthetic_net is None:
                    self._synthetic_net = synthetic_network(
                        without_network(self.fixed_world), days=self.traffic_days, seed=0)
                net = self._synthetic_net
            else:
                net = synthetic_network(without_network(world), days=self.traffic_days,
                                        seed=int(rng.integers(1 << 30)))
            world = with_network(without_network(world), net)
        if world.network is not None:
            world = with_day(world, int(rng.integers(world.network.days)))
        if self.lambda_range:
            self.time_cost = float(rng.uniform(*self.lambda_range))
        else:
            self.time_cost = self.time_cost_per_hour
        return world, rng

    def _next_base_world(self):
        """(world, rng) for the next episode; rng also draws random windows,
        so pooled (eval/test) episodes get repeatable windows too."""
        if self.fixed_world is not None:
            if not self.randomize_order:
                rng = (np.random.default_rng(self._next_pool_seed())
                       if self.world_seed_pool else self.np_random)
                return self.fixed_world, rng
            # a pool makes the sampled orders repeatable (eval/test)
            rng = (np.random.default_rng(self._next_pool_seed())
                   if self.world_seed_pool else self.np_random)
            n = self.fixed_world.num_customers
            k = self._sample_num_visit(n, rng)
            order = rng.permutation(n)[:k]
            return with_visit_order(self.fixed_world, [int(i) for i in order]), rng

        if self.world_seed_pool:
            world_seed = self._next_pool_seed()
            rng = np.random.default_rng(world_seed)
        elif self.randomize_world:
            world_seed = int(self.np_random.integers(*TRAIN_SEED_RANGE))
            rng = self.np_random
        else:
            if self.world is not None and self._base_world is not None:
                return self._base_world, self.np_random
            world_seed = self.base_seed
            rng = np.random.default_rng(world_seed)

        n_st = self.num_stations
        if self.station_range:
            n_st = int(rng.integers(self.station_range[0], self.station_range[1] + 1))
        world = generate_world(
            num_customers=self.num_customers,
            num_stations=n_st,
            grid_size=self.grid_size,
            num_visit=self._sample_num_visit(self.num_customers, rng),
            seed=world_seed,
            demand_range=self.demand_range,
            params=self.world_params,
        )
        self._base_world = world
        return world, rng

    # ------------------------------------------------------------------ #
    # Reset
    # ------------------------------------------------------------------ #
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.world, rng = self._next_world()
        if self.world.num_stations > self.max_stations:
            raise ValueError(f"map has {self.world.num_stations} stations but this env has "
                             f"{self.max_stations} station slots")

        w = self.world
        self.current_node_idx = w.depot.index
        self.battery = w.battery_capacity
        self.time = w.start_time
        self.leg_index = 0
        self.total_distance = 0.0
        self.total_charge_cost = 0.0
        self.total_distance_cost = 0.0
        self.total_energy_charged = 0.0
        self.total_penalty = 0.0
        self.total_time_cost = 0.0
        self.late_stops = 0
        self.late_hours = 0.0
        self.wait_hours = 0.0
        self.done = False
        self.log = []
        self.path = [w.depot.index]       # every node driven through, for plots
        self.charges = []                 # (station name, hour, price, kWh, $)
        self._mask_cache = None

        # mandatory stops: [cust_1, ..., cust_N, depot]
        self.mandatory_sequence = (
            [w.customers[i].index for i in w.visit_order] + [w.depot.index]
        )
        # kWh per distance unit on each leg (load / speed dependent, Track 3);
        # every value is exactly consumption_per_dist when the physics is off
        self.leg_load = w.leg_loads()
        self.leg_rate = w.leg_rates()
        self.uniform_rate = (w.network is None
                             and all(r == w.consumption_per_dist for r in self.leg_rate))
        self.min_battery_on_arrival = self._compute_min_battery()
        self._compute_route_tables()
        self._set_windows(rng)
        if not self._obs_on_reset:
            # the batched Rust env builds the observation itself (envs/rust_vec_env.py)
            return np.zeros(self.obs_dim, dtype=np.float32), {}
        return self._get_obs(), {}

    def export_episode(self) -> dict:
        """Everything the batched Rust env (evrp_core.BatchEnv, envs/rust_vec_env.py)
        needs to run this episode from its current state: the solver's problem
        dict plus the whole-route tables and the observation's constants."""
        import numpy as _np
        from utils.optimal_solver import _f64, _rust_problem
        w = self.world
        net = w.network is not None
        d = _rust_problem(self, 0.0, None)
        d.update(
            leg_len=_f64(self.leg_len), leg_prefix=_f64(self.leg_prefix),
            detour=_f64(self.detour), to_station=_f64(self.to_station),
            leg_start=[int(x) for x in self.leg_start], e_prefix=_f64(self.e_prefix),
            e_to_station_max=_f64(self.e_to_station_max) if net else b"",
            leg_load=[float(x) for x in self.leg_load],
            latest_arrival=[float(x) for x in self.latest_arrival],
            xy=_f64(_np.array([self._xy(i) for i in range(w.num_nodes)], dtype=_np.float64)),
            price_min=float(w.price_min), price_max=float(w.price_max),
            max_dist=float(w.distance_matrix.max()) + EPS, dmax=float(w.distance_matrix.max()),
            payload=float(w.payload_capacity), taper_soc=float(w.taper_soc),
            taper_end_rate=float(w.taper_end_rate))
        return d

    def batch_config(self) -> dict:
        """Settings shared by every env of a evrp_core.BatchEnv."""
        if not self.station_encoder:
            raise ValueError("the batched Rust env supports station-encoder observations only")
        return {"price_lookahead": int(self.price_lookahead), "route_horizon": int(self.route_horizon),
                "max_stations": int(self.max_stations), "n_levels": int(self.num_levels),
                "physics_obs": bool(self.physics_obs), "lambda_obs": bool(self.lambda_obs),
                "tw_obs_scale": float(self.tw_obs_scale),
                "completion_bonus": float(self.completion_bonus)}

    def _build_mask_engine(self):
        """Rust action mask for this episode (None: use the Python one)."""
        if self.mask_backend == "python":
            return None
        try:
            import evrp_core
            from utils.optimal_solver import _rust_problem
        except ImportError:
            if self.mask_backend == "rust":
                raise
            return None
        if not hasattr(evrp_core, "MaskEngine"):
            if self.mask_backend == "rust":
                raise ImportError("evrp_core has no MaskEngine: rebuild rust/evrp_core")
            return None
        return evrp_core.MaskEngine(_rust_problem(self, 0.0, None))

    # ------------------------------------------------------------------ #
    # Whole-route tables (the full graph and the full visit order are known)
    # ------------------------------------------------------------------ #
    def _compute_route_tables(self) -> None:
        """Per-leg tables over the WHOLE route, computed once per episode.
        Leg j runs from leg_start[j] (depot for j=0) to mandatory_sequence[j];
        the last leg is the return to the depot.
          leg_len[j]       direct length of leg j
          leg_prefix[j]    direct distance from the depot to the start of leg j
          detour[j, s]     extra distance of doing leg j via station s
          e_prefix[j]      energy of driving direct from the depot to the start of leg j
          e_station_to_end[j, s]  energy from station s (reached on leg j) to the
                           end of the route, driving direct (used by the clamp)
        Distances are used by the observation (graph_obs=True)."""
        # Array form of the per-element definitions in the docstring: the same
        # floating-point operations element by element (distances widened from
        # float32 exactly as World.dist does), so the values are unchanged.
        w = self.world
        seq = self.mandatory_sequence
        starts = [w.depot.index] + seq[:-1]
        self.leg_start = starts
        D = np.asarray(w.distance_matrix, dtype=np.float64)
        a_idx, b_idx = np.array(starts), np.array(seq)
        st = np.array([s.index for s in w.stations], dtype=int)
        self.leg_len = D[a_idx, b_idx]
        self.leg_prefix = np.concatenate([[0.0], np.cumsum(self.leg_len)])
        d_as = D[np.ix_(a_idx, st)]                # (legs, stations): start of leg j -> s
        d_sb = D[np.ix_(st, b_idx)].T              # (legs, stations): s -> end of leg j
        self.detour = d_as + d_sb - self.leg_len[:, None]
        # distance from the start of leg j to station s, and from station s
        # (reached on leg j) to the end of the route, driving direct
        self.to_station = d_as.copy()
        rest = (self.leg_prefix[-1] - self.leg_prefix[1:])[:, None]
        self.station_to_end = d_sb + rest
        if self.uniform_rate:
            # same floating-point operations as before Track 3
            self.e_prefix = self.leg_prefix * w.consumption_per_dist
            self.e_station_to_end = self.station_to_end * w.consumption_per_dist
        elif w.network is None:
            rate = np.asarray(self.leg_rate)
            self.e_prefix = np.concatenate([[0.0], np.cumsum(self.leg_len * rate)])
            self.e_station_to_end = d_sb * rate[:, None] + (self.e_prefix[-1] - self.e_prefix[1:])[:, None]
        else:
            # road traffic: worst case over the day (safe charge targets/clamp);
            # leg_energy_max(a, b, j) = (dist(a, b) x rate[j]) x fmax[a, b]
            rate = np.asarray(self.leg_rate, dtype=np.float64)
            fmax = np.asarray(w.network.fmax, dtype=np.float64)
            self.e_prefix = np.concatenate([[0.0], np.cumsum(
                (self.leg_len * rate) * fmax[a_idx, b_idx])])
            self.e_station_to_end = ((d_sb * rate[:, None]) * fmax[np.ix_(st, b_idx)].T
                                     + (self.e_prefix[-1] - self.e_prefix[1:])[:, None])
            # worst-case energy from the start of leg j to station s: fixed for
            # the episode, used by the observation's price view
            self.e_to_station_max = (d_as * rate[:, None]) * fmax[np.ix_(a_idx, st)]
        # solver lower bounds (Track 4): least energy and fastest time over
        # the day for the direct rest of the route after leg j
        if w.network is not None or self.time_cost:
            n_legs = len(seq)
            e_min = [w.min_energy_dist(a, b) * self.leg_rate[j]
                     for j, (a, b) in enumerate(zip(starts, seq))]
            t_min = [w.min_travel_time(a, b) + self.service(j)
                     for j, (a, b) in enumerate(zip(starts, seq))]
            self.e_suffix_min = [float(sum(e_min[j + 1:])) for j in range(n_legs)]
            self.t_suffix_min = [float(sum(t_min[j + 1:])) for j in range(n_legs)]
        xs = [n.x for n in w.all_nodes]
        ys = [n.y for n in w.all_nodes]
        self._xy_box = (min(xs), min(ys), max(max(xs) - min(xs), max(ys) - min(ys)) + EPS)

    def _xy(self, node_idx: int) -> Tuple[float, float]:
        x0, y0, span = self._xy_box
        n = self.world.all_nodes[node_idx]
        return (n.x - x0) / span, (n.y - y0) / span

    def _graph_features(self, max_dist: float, pnorm) -> np.ndarray:
        """What the agent knows about the whole map and the whole remaining
        route (fixed size, whatever the route length):
          * map layout: (x, y) of the vehicle and of every station
          * the next H legs after the current one: length, and the cheapest
            station detour on that leg (zeros past the end of the route)
          * for each station, over ALL remaining legs including the current
            one and the return to the depot:
              best_detour    smallest extra distance to use it on some leg
              legs_until     how many legs ahead that best chance is
              price_then     its price at the (estimated) time we'd get there
              reach_energy   energy to get there from here, driving direct (÷cap)
        """
        w = self.world
        M = w.num_stations
        H = self.route_horizon
        cap = w.battery_capacity
        j0 = self.leg_index
        n_legs = len(self.mandatory_sequence)

        layout = [*self._xy(self.current_node_idx)]
        for s in range(M):
            layout.extend(self._xy(w.station_global_index(s)))

        ahead = self._legs_ahead(max_dist)

        best = np.zeros(M, dtype=np.float32)
        until = np.zeros(M, dtype=np.float32)
        price = np.zeros(M, dtype=np.float32)
        reach = np.zeros(M, dtype=np.float32)
        if j0 < n_legs and self.graph_version == 1:
            rest = self.detour[j0:]                      # (legs left, M)
            jbest = rest.argmin(axis=0)                  # first leg with the best detour
            for s in range(M):
                j = j0 + int(jbest[s])
                s_glob = w.station_global_index(s)
                d = (self.leg_prefix[j] - self.leg_prefix[j0]
                     + w.dist(self.leg_start[j], s_glob))
                best[s] = max(0.0, rest[jbest[s], s]) / max_dist
                until[s] = _squash(int(jbest[s]), 10.0)
                price[s] = pnorm(w.price_at(s, self.time + d / w.speed))
                reach[s] = min(1.0, w.energy_for_dist(d) / cap)

        if self.graph_version == 2:
            return np.concatenate([np.array(layout, dtype=np.float32), ahead,
                                   self._price_view(max_dist, pnorm)])
        return np.concatenate([np.array(layout, dtype=np.float32), ahead,
                               best, until, price, reach])

    def _legs_ahead(self, max_dist: float) -> np.ndarray:
        """The next H legs after the current one: length and cheapest station
        detour on it (÷ max distance), zeros past the end of the route."""
        H = self.route_horizon
        j0 = self.leg_index
        n_legs = len(self.mandatory_sequence)
        ahead = np.zeros(2 * H, dtype=np.float32)
        for h in range(H):
            j = j0 + 1 + h
            if j < n_legs:
                ahead[2 * h] = self.leg_len[j] / max_dist
                ahead[2 * h + 1] = max(0.0, self.detour[j].min()) / max_dist
        return ahead

    def _price_view(self, max_dist: float, pnorm) -> np.ndarray:
        """graph_version=2: where along the WHOLE remaining route energy is
        cheap. For every (remaining leg j, station s) estimate when the
        vehicle would get to s driving direct from here (no charging time),
        the price then, and the energy that takes. Per station:
          reach_price   cheapest price at s on a leg it can reach on the
                        battery it has now (1 if none)
          reach_until   how many legs ahead that is, squashed x/(x+10)
          reach_detour  detour of that leg (÷ max distance)
          later_price   cheapest price at s on any later leg (j > current)
        Route-wide (4):
          cheapest later price reachable on the current battery, cheapest
          later price at all, battery left on getting to the reachable one
          (÷cap), energy still needed after the cheapest one to finish (÷cap).
        """
        w = self.world
        M = w.num_stations
        cap = w.battery_capacity
        j0 = self.leg_index
        n_legs = len(self.mandatory_sequence)
        out = np.zeros(4 * M + 4, dtype=np.float32)
        out[0:M] = 1.0
        out[3 * M:4 * M] = 1.0
        out[4 * M:4 * M + 2] = 1.0
        if j0 >= n_legs:
            return out
        d = (self.leg_prefix[j0:n_legs] - self.leg_prefix[j0])[:, None] + self.to_station[j0:]
        if w.network is not None:
            t_at = self._arrival_estimates(j0, n_legs)
        else:
            t_at = self.time + d / w.speed
        if w.service_time and w.network is None:
            # customers served on the way: one per leg already passed
            t_at = t_at + w.service_time * np.arange(n_legs - j0)[:, None]
        hours = (t_at % 24.0).astype(int) % 24
        prices = (w.price_schedule[np.arange(M)[None, :], hours] - w.price_min) / (
            w.price_max - w.price_min + EPS)
        if self.uniform_rate:
            energy = d * w.consumption_per_dist
        elif w.network is None:
            energy = ((self.e_prefix[j0:n_legs] - self.e_prefix[j0])[:, None]
                      + self.to_station[j0:] * np.asarray(self.leg_rate[j0:n_legs])[:, None])
        else:
            energy = ((self.e_prefix[j0:n_legs] - self.e_prefix[j0])[:, None]
                      + self.e_to_station_max[j0:n_legs])
        ok = energy <= self.battery + EPS
        reach = np.where(ok, prices, np.inf)
        jr = reach.argmin(axis=0)
        has = np.isfinite(reach.min(axis=0))
        for s in range(M):
            if has[s]:
                out[s] = prices[jr[s], s]
                out[M + s] = _squash(int(jr[s]), 10.0)
                out[2 * M + s] = max(0.0, self.detour[j0 + jr[s], s]) / max_dist
        if prices.shape[0] > 1:
            later = prices[1:]
            out[3 * M:4 * M] = later.min(axis=0)
            rl = np.where(ok[1:], later, np.inf)
            if np.isfinite(rl).any():
                j, s = np.unravel_index(rl.argmin(), rl.shape)
                out[4 * M] = rl[j, s]
                out[4 * M + 2] = (self.battery - energy[j + 1, s]) / cap
            j, s = np.unravel_index(later.argmin(), later.shape)
            out[4 * M + 1] = later[j, s]
            out[4 * M + 3] = min(1.0, self.e_station_to_end[j0 + 1 + j, s] / cap)
        return out

    # ------------------------------------------------------------------ #
    # Time windows
    # ------------------------------------------------------------------ #
    def _set_windows(self, rng) -> None:
        """Fill tw_earliest / tw_latest (one entry per mandatory stop; the
        final depot has none) and the tightened latest_arrival table."""
        w = self.world
        n = len(self.mandatory_sequence)
        self.tw_earliest = [0.0] * n
        self.tw_latest = [float("inf")] * n
        # the mask engine reads arrivals and batteries only, which windows do
        # not change, so it is built once here and also drives the reference
        # plan of random windows
        self._mask_engine = self._build_mask_engine()
        mode = self.time_windows
        if mode == "map" and w.has_windows:
            for j, ci in enumerate(w.visit_order):
                self.tw_earliest[j], self.tw_latest[j] = w.window(ci)
        elif mode == "random" and rng.random() < self.tw_prob:
            self._random_windows(rng)
        self._compute_latest_arrival()

    def _random_windows(self, rng) -> None:
        """Random windows that are always achievable: drive a reference plan
        (fastest valid action every leg) and put each deadline a random
        slack after its reference arrival; the window opens a random width
        before the deadline (so arriving early sometimes means waiting)."""
        self.latest_arrival = [float("inf")] * len(self.mandatory_sequence)
        w_service = self.world.service_time
        node, b, t = self.current_node_idx, self.battery, self.time
        for j in range(len(self.mandatory_sequence) - 1):
            if self._mask_engine is not None:
                fast = self._mask_engine.fastest(node, b, t, j)
                if fast is None:
                    break
                _, r_battery, r_arrival, r_target = fast
            else:
                legs = self.valid_legs(node, b, t, j)
                if not legs:
                    break
                _, r = min(legs, key=lambda x: x[1].arrival)
                r_battery, r_arrival, r_target = r.battery, r.arrival, r.target
            latest = r_arrival + float(rng.uniform(*self.tw_slack))
            earliest = max(self.world.start_time,
                           latest - float(rng.uniform(*self.tw_width)))
            self.tw_earliest[j], self.tw_latest[j] = earliest, latest
            node, b, t = r_target, r_battery, max(r_arrival, earliest)
            if w_service:
                t = t + self.service(j)

    def _arrival_estimates(self, j0: int, n_legs: int) -> np.ndarray:
        """Road traffic: estimated time of reaching each station on each
        remaining leg, driving the route direct from now with time-dependent
        travel times (and the service at the stops on the way)."""
        w = self.world
        out = np.zeros((n_legs - j0, w.num_stations))
        st = np.array([s.index for s in w.stations])
        t = self.time
        for j in range(j0, n_legs):
            a = self.leg_start[j]
            out[j - j0] = t + w.network.travel_times(a, st, t)
            t = t + w.travel_time(a, self.mandatory_sequence[j], t) + self.service(j)
        return out

    def _compute_latest_arrival(self) -> None:
        """latest_arrival[j] = latest time to reach stop j and still be able
        to reach every later stop on time (driving direct, the fastest way).
        A necessary condition, used to keep the mask from walking into a
        deadline it can no longer meet. Includes the service time at stop j."""
        w = self.world
        seq = self.mandatory_sequence
        la = list(self.tw_latest)
        for j in range(len(seq) - 2, -1, -1):
            nxt = la[j + 1] - w.min_travel_time(seq[j], seq[j + 1])
            if w.service_time:
                nxt = nxt - self.service(j)
            if nxt < self.tw_earliest[j]:
                nxt = float("inf")     # the next stop is late whatever we do here
            la[j] = min(la[j], nxt)
        self.latest_arrival = la

    @property
    def has_windows(self) -> bool:
        return any(np.isfinite(l) for l in self.tw_latest)

    # ------------------------------------------------------------------ #
    # Transition model (shared by step, the mask, baselines and the solver)
    # ------------------------------------------------------------------ #
    def charge_target(self, station: int, level: int, leg: int) -> float:
        """Battery the vehicle leaves `station` with, for charge level `level`
        on leg `leg`: the chosen fraction of capacity, but never less than
        what is needed to reach the next stop and still finish the route."""
        w = self.world
        cap = w.battery_capacity
        target = self.mandatory_sequence[leg]
        enough = (self.leg_energy_max(w.station_global_index(station), target, leg)
                  + self.min_battery_on_arrival[leg])
        goal = min(cap, max(self.charge_levels[level] * cap, enough))
        if self.clamp_to_finish:
            # energy left at the depot is worth nothing: never charge beyond
            # what driving from here straight to the end of the route needs
            finish = float(self.e_station_to_end[leg, station])
            goal = min(goal, max(enough, finish))
        return goal

    def leg_energy(self, d: float, leg: int) -> float:
        """Energy to drive distance d on leg `leg` (that leg's load and speed)."""
        return d * self.leg_rate[leg]

    def leg_energy_at(self, a: int, b: int, leg: int, t: float) -> float:
        """Energy for a -> b on leg `leg` leaving at time t (traffic, Track 4)."""
        e = self.leg_energy(self.world.dist(a, b), leg)
        if self.world.network is None:
            return e
        return e * self.world.energy_factor(a, b, t)

    def leg_energy_max(self, a: int, b: int, leg: int) -> float:
        """Largest energy for a -> b on leg `leg` over the day: the safe value
        for the mask's need table and charge targets."""
        e = self.leg_energy(self.world.dist(a, b), leg)
        if self.world.network is None:
            return e
        return e * self.world.energy_factor_max(a, b)

    def simulate(self, node: int, battery: float, time: float, leg: int,
                 action: int) -> Optional[Leg]:
        """Drive leg `leg` from (node, battery, time) using `action`.
        Pure function of its arguments; returns None if the leg can't be
        driven (the battery would run flat on the way)."""
        w = self.world
        target = self.mandatory_sequence[leg]
        station, level = self.decode(int(action))
        if w.network is not None:
            return self._simulate_traffic(node, battery, time, leg, station, level)

        if station is None:
            d = w.dist(node, target)
            e = self.leg_energy(d, leg)
            if e > battery + EPS:
                return None
            return self._finish(Leg(None, target, d, d * w.distance_cost_per_unit,
                                    0.0, 0.0, 0.0, time,
                                    battery - e, time + d / w.speed, time + d / w.speed),
                                leg, time)

        if station >= w.num_stations:
            return None                 # padding slot: no such station on this map
        s_glob = w.station_global_index(station)
        d1, d2 = w.dist(node, s_glob), w.dist(s_glob, target)
        e1, e2 = self.leg_energy(d1, leg), self.leg_energy(d2, leg)
        if e1 > battery + EPS:
            return None
        b_station = battery - e1
        t_station = time + d1 / w.speed
        leave = max(b_station, self.charge_target(station, level, leg))
        if e2 > leave + EPS:
            return None
        energy = leave - b_station
        price = w.price_at(station, t_station)
        t_leave = t_station + w.charge_time(energy, b_station)
        d = d1 + d2
        return self._finish(Leg(station, target, d, d * w.distance_cost_per_unit,
                                energy, price, price * energy, t_station,
                                leave - e2, t_leave + d2 / w.speed,
                                t_leave + d2 / w.speed), leg, time)

    def _simulate_traffic(self, node, battery, time, leg, station, level) -> Optional[Leg]:
        """simulate() on a road network: travel time and energy depend on the
        departure time of each part of the leg."""
        w = self.world
        target = self.mandatory_sequence[leg]
        if station is None:
            d = w.dist(node, target)
            e = self.leg_energy_at(node, target, leg, time)
            if e > battery + EPS:
                return None
            arrival = time + w.travel_time(node, target, time)
            return self._finish(Leg(None, target, d, d * w.distance_cost_per_unit,
                                    0.0, 0.0, 0.0, time, battery - e, arrival, arrival),
                                leg, time)
        if station >= w.num_stations:
            return None
        s_glob = w.station_global_index(station)
        d1, d2 = w.dist(node, s_glob), w.dist(s_glob, target)
        e1 = self.leg_energy_at(node, s_glob, leg, time)
        if e1 > battery + EPS:
            return None
        b_station = battery - e1
        t_station = time + w.travel_time(node, s_glob, time)
        leave = max(b_station, self.charge_target(station, level, leg))
        energy = leave - b_station
        price = w.price_at(station, t_station)
        t_leave = t_station + w.charge_time(energy, b_station)
        e2 = self.leg_energy_at(s_glob, target, leg, t_leave)
        if e2 > leave + EPS:
            return None
        arrival = t_leave + w.travel_time(s_glob, target, t_leave)
        d = d1 + d2
        return self._finish(Leg(station, target, d, d * w.distance_cost_per_unit,
                                energy, price, price * energy, t_station,
                                leave - e2, arrival, arrival), leg, time)

    def _finish(self, r: Leg, leg: int, start: float) -> Leg:
        """_arrive, then the cost of time: lambda x hours from leaving the
        previous stop to being ready to leave this one (Track 4)."""
        r = self._arrive(r, leg)
        if self.time_cost:
            r = r._replace(time_cost=self.time_cost * (r.time - start))
        return r

    def service(self, leg: int) -> float:
        """Hours spent at stop `leg` (customers only, not the final depot)."""
        return self.world.service_time if leg < len(self.mandatory_sequence) - 1 else 0.0

    def _arrive(self, r: Leg, leg: int) -> Leg:
        """Apply the time window of stop `leg` to a leg that reaches it:
        wait for the window to open, then serve the customer (service_time).
        Lateness is judged on arrival."""
        early, late = self.tw_earliest[leg], self.tw_latest[leg]
        t = max(r.arrival, early)
        if self.world.service_time:
            sv = self.service(leg)
            t = t + sv
            r = r._replace(service_hours=sv)
        late_h = r.arrival - late
        if late_h > EPS:
            pen = self.late_penalty_fixed + self.late_penalty_per_hour * late_h
            return r._replace(time=t, late_hours=late_h, penalty=pen)
        return r._replace(time=t)

    def valid_legs(self, node: int, battery: float, time: float,
                   leg: int) -> List[Tuple[int, Leg]]:
        """Every action that keeps the route finishable, with its outcome.
        Detours that would charge nothing are left out (going direct is
        always at least as good then)."""
        need = self.min_battery_on_arrival[leg]
        out = []
        for a in range(self.action_space.n):
            r = self.simulate(node, battery, time, leg, a)
            if r is None or r.battery < need - EPS:
                continue
            if r.station is not None and r.energy_charged <= EPS:
                continue
            out.append((a, r))
        return out

    # ------------------------------------------------------------------ #
    # Step
    # ------------------------------------------------------------------ #
    def step(self, action: int):
        assert not self.done, "Episode is done — call reset()"
        action = int(action)
        w = self.world
        leg = self.simulate(self.current_node_idx, self.battery, self.time,
                            self.leg_index, action)
        self._mask_cache = None

        if leg is None:
            station, _ = self.decode(action)
            to = (w.station_global_index(station) if station is not None
                  else self.mandatory_sequence[self.leg_index])
            self.done = True
            self.log.append(f"DEAD: {w.all_nodes[self.current_node_idx].name} -> "
                            f"{w.all_nodes[to].name}, battery {self.battery:.1f} kWh "
                            f"is not enough")
            return self._get_obs(), -self._death_penalty(), True, False, {"dead": True}

        frm = w.all_nodes[self.current_node_idx].name
        dst = w.all_nodes[leg.target].name
        if leg.station is not None:
            s_glob = w.station_global_index(leg.station)
            s_name = w.all_nodes[s_glob].name
            d1 = w.dist(self.current_node_idx, s_glob)
            self.log.append(f"{frm} -> {s_name}: {d1:.1f}{w.unit}, "
                            f"bat={self.battery - self.leg_energy(d1, self.leg_index):.1f}, "
                            f"t={leg.charge_hour:.1f}h")
            self.log.append(f"  CHARGE {s_name}: +{leg.energy_charged:.1f}kWh "
                            f"@${leg.charge_price:.3f} = ${leg.charge_cost:.2f}")
            self.charges.append((s_name, leg.charge_hour % 24, leg.charge_price,
                                 leg.energy_charged, leg.charge_cost))
            self.path.append(s_glob)
            frm = s_name
            d2 = leg.distance - d1
        else:
            d2 = leg.distance
        note = ""
        if leg.late_hours > 0:
            note = f"  LATE by {leg.late_hours:.1f}h (-${leg.penalty:.2f})"
        elif leg.wait > EPS:
            note = f"  early, waits {leg.wait:.1f}h"
        if np.isfinite(self.tw_latest[self.leg_index]):
            note = (f"  window [{self.tw_earliest[self.leg_index]:.1f}, "
                    f"{self.tw_latest[self.leg_index]:.1f}]" + note)
        self.log.append(f"{frm} -> {dst}: {d2:.1f}{w.unit}, bat={leg.battery:.1f}, "
                        f"t={leg.arrival:.1f}h{note}")
        self.path.append(leg.target)

        self.battery = leg.battery
        self.time = leg.time
        self.current_node_idx = leg.target
        self.total_distance += leg.distance
        self.total_distance_cost += leg.distance_cost
        self.total_charge_cost += leg.charge_cost
        self.total_energy_charged += leg.energy_charged
        self.total_penalty += leg.penalty
        self.total_time_cost += leg.time_cost
        self.wait_hours += leg.wait
        if leg.late_hours > 0:
            self.late_stops += 1
            self.late_hours += leg.late_hours

        reward = -leg.objective
        info = {}
        self.leg_index += 1
        terminated = self.leg_index >= len(self.mandatory_sequence)
        if terminated:
            self.done = True
            reward += self.completion_bonus
            info.update(self.summary())
        return self._get_obs(), reward, terminated, False, info

    def summary(self) -> dict:
        w = self.world
        avg_paid = (self.total_charge_cost / self.total_energy_charged
                    if self.total_energy_charged > 0 else float("nan"))
        cost = self.total_distance_cost + self.total_charge_cost
        n_windows = sum(1 for l in self.tw_latest if np.isfinite(l))
        return {
            "objective": cost + self.total_penalty + self.total_time_cost,  # what the agent minimises
            "time_cost": self.total_time_cost,
            "route_hours": self.time - w.start_time,
            "time_cost_per_hour": self.time_cost,
            "total_cost": cost,
            "lateness_penalty": self.total_penalty,
            "late_stops": self.late_stops,
            "late_hours": self.late_hours,
            "wait_hours": self.wait_hours,
            "windowed_stops": n_windows,
            "total_distance": self.total_distance,
            "total_distance_cost": self.total_distance_cost,
            "total_charge_cost": self.total_charge_cost,
            "energy_charged": self.total_energy_charged,
            "final_battery": self.battery,
            "num_charges": len(self.charges),
            "avg_price_paid": avg_paid,
            "market_avg_price": w.avg_price(),
            "finish_time": self.time,
            # distance cost of driving the whole route direct: the part of
            # the cost no charging plan can change (the visit order is fixed)
            "route_distance_cost": float(self.leg_prefix[-1]) * w.distance_cost_per_unit,
        }

    def _death_penalty(self) -> float:
        # Worse than the most expensive possible completion of the remaining
        # legs, so the agent can never "prefer" running out of battery.
        w = self.world
        remaining = len(self.mandatory_sequence) - self.leg_index
        extra = remaining * self.time_cost * 24.0 if self.time_cost else 0.0
        return 100.0 + remaining * (w.battery_capacity * w.price_max
                                    + 2 * w.distance_matrix.max() * w.distance_cost_per_unit) + extra

    # ------------------------------------------------------------------ #
    # Feasibility helpers
    # ------------------------------------------------------------------ #
    def _compute_min_battery(self) -> list:
        """need[j] = least battery the vehicle must have on arriving at
        mandatory stop j to be able to finish the route (charging allowed).

        Worked backwards from the depot. Charging to full is the most a
        station can give, so partial charging doesn't change this bound: from
        stop X (next stop Y) the route can be finished with battery b iff
            b >= e(X,Y) + need[Y]                       (go direct), or
            b >= e(X,s) for a station s with
                 capacity - e(s,Y) >= need[Y]           (detour via s).
        e() uses the rate of the leg X -> Y (leg j+1): the load on a leg is
        fixed by the visit order, so the table stays exact with Track 3.
        """
        w = self.world
        cap = w.battery_capacity
        seq = self.mandatory_sequence
        need = [0.0] * len(seq)
        # leg_energy_max for every station at once (same operations per element)
        D = np.asarray(w.distance_matrix, dtype=np.float64)
        st = np.array([s.index for s in w.stations], dtype=int)
        fmax = None if w.network is None else np.asarray(w.network.fmax, dtype=np.float64)
        for j in range(len(seq) - 2, -1, -1):
            x, y = seq[j], seq[j + 1]
            best = self.leg_energy_max(x, y, j + 1) + need[j + 1]
            if st.size:
                rate = self.leg_rate[j + 1]
                e_sy, e_xs = D[st, y] * rate, D[x, st] * rate
                if fmax is not None:
                    e_sy, e_xs = e_sy * fmax[st, y], e_xs * fmax[x, st]
                ok = cap - e_sy >= need[j + 1] - EPS
                if ok.any():
                    best = min(best, float(e_xs[ok].min()))
            need[j] = best if best <= cap + EPS else float("inf")
        return need

    def action_masks(self) -> np.ndarray:
        """Valid actions (used by MaskablePPO and the baselines).

        An action is valid only if the vehicle arrives at the next stop with
        enough charge to still finish the whole route. Following the mask
        therefore never runs the battery flat. With time windows, actions
        that arrive on time (see latest_arrival) are kept whenever there are
        any; otherwise lateness can't be avoided and every safe action is kept.
        """
        if self._mask_cache is not None:
            return self._mask_cache.copy()
        n = self.action_space.n
        mask = np.zeros(n, dtype=bool)
        if self.leg_index >= len(self.mandatory_sequence):
            mask[0] = True
            return mask

        args = (self.current_node_idx, self.battery, self.time, self.leg_index)
        if self._mask_engine is not None:
            m = self._mask_engine.mask(*args, self.latest_arrival[self.leg_index] + EPS)
            mask[:len(m)] = m
            self._mask_cache = mask
            return mask.copy()
        legs = self.valid_legs(*args)
        deadline = self.latest_arrival[self.leg_index] + EPS
        on_time = [a for a, r in legs if r.arrival <= deadline]
        for a in (on_time or [a for a, _ in legs]):
            mask[a] = True
        if not mask.any():
            # route already infeasible: allow anything drivable
            for a in range(n):
                mask[a] = self.simulate(*args, a) is not None
        if not mask.any():
            mask[0] = True          # stranded: let the episode end with the penalty
        self._mask_cache = mask
        return mask.copy()

    def station_mask(self, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """(M,) bool — stations with at least one valid charge level (M = this
        map's stations; padding slots are left out)."""
        mask = self.action_masks() if mask is None else mask
        return mask[1:].reshape(self.max_stations, self.num_levels).any(axis=1)[
            :self.world.num_stations]

    # ------------------------------------------------------------------ #
    # Observation
    # ------------------------------------------------------------------ #
    def _physics_features(self, has_next: bool):
        """physics_obs=True: (global values, per-station values) in [0, 1].
        Global: load carried now (÷ payload), extra consumption on this leg
        (rate ÷ base − 1), taper knee, taper end rate, hours to charge to full
        from here (squashed), service time per stop, service hours still to do.
        Per station: hours a "just enough" charge would take there."""
        w = self.world
        M, j = w.num_stations, self.leg_index
        cap = w.battery_capacity
        n_cust = len(self.mandatory_sequence) - 1
        load = self.leg_load[j] / w.payload_capacity if has_next else 0.0
        extra = (self.leg_rate[j] / w.consumption_per_dist - 1.0) if has_next else 0.0
        full_h = w.charge_time(max(0.0, cap - self.battery), self.battery)
        glob = np.array([
            load, min(1.0, max(0.0, extra)),
            w.taper_soc if w.has_taper else 1.0,
            w.taper_end_rate if w.has_taper else 1.0,
            _squash(full_h, 1.0),
            _squash(w.service_time, 0.25),
            _squash(w.service_time * max(0, n_cust - j), 4.0),
        ], dtype=np.float32)
        rows = np.zeros(M, dtype=np.float32)
        if has_next:
            for s in range(M):
                b = self.battery - self.leg_energy_at(
                    self.current_node_idx, w.station_global_index(s), j, self.time)
                add = self.charge_target(s, 0, j) - b
                if b >= 0 and add > 0:
                    rows[s] = _squash(w.charge_time(add, b), 0.5)
        return glob, rows

    def _encoder_obs(self, base, max_dist, pnorm, current_prices, arrival_prices,
                     future_prices, detour_dists, min_charge, reachable,
                     phys=None, lam=None) -> np.ndarray:
        """station_encoder=True: global features, then one row of the same
        features per station slot (see station_encoder_layout)."""
        w = self.world
        M, S, K = w.num_stations, self.max_stations, self.price_lookahead
        pv = self._price_view(max_dist, pnorm)            # 4M per-station + 4 route-wide
        glob = np.concatenate([base, np.array(self._xy(self.current_node_idx), dtype=np.float32),
                               self._legs_ahead(max_dist), pv[4 * M:4 * M + 4]]
                              + ([phys[0]] if phys is not None else [])
                              + ([lam] if lam is not None else []))
        rows = np.zeros((S, self.layout["row_dim"]), dtype=np.float32)
        for s in range(M):
            x, y = self._xy(w.station_global_index(s))
            rows[s] = np.concatenate([
                [current_prices[s], arrival_prices[s]], future_prices[s * K:(s + 1) * K],
                [detour_dists[s], min_charge[s], reachable[s], x, y,
                 pv[s], pv[M + s], pv[2 * M + s], pv[3 * M + s]],
                [phys[1][s]] if phys is not None else [], [1.0]])
        obs = np.concatenate([glob, rows.ravel()])
        return np.clip(obs, 0.0, 1.0).astype(np.float32)

    def _get_obs(self) -> np.ndarray:
        w = self.world
        M = w.num_stations
        K = self.price_lookahead
        cap = w.battery_capacity
        max_dist = float(w.distance_matrix.max()) + EPS
        p_span = w.price_max - w.price_min + EPS

        def pnorm(p):
            return (p - w.price_min) / p_span

        seq = self.mandatory_sequence
        has_next = self.leg_index < len(seq)
        next_idx = seq[self.leg_index] if has_next else self.current_node_idx

        battery_soc = self.battery / cap
        progress = self.leg_index / len(seq)
        dist_to_next = w.dist(self.current_node_idx, next_idx)
        time_norm = (self.time % 24.0) / 24.0

        # energy to finish the whole remaining route without detours
        remaining = [self.current_node_idx] + seq[self.leg_index:]
        rem_energy = sum(self.leg_energy_max(a, b, self.leg_index + i)
                         for i, (a, b) in enumerate(zip(remaining, remaining[1:])))
        shortfall = max(0.0, rem_energy - self.battery)
        following = (w.dist(next_idx, seq[self.leg_index + 1])
                     if self.leg_index + 1 < len(seq) else 0.0)
        legs_left = len(seq) - self.leg_index

        # time windows: slack to the (tightened) deadline of the next stop if
        # driven direct, and how long the vehicle would wait there
        tw_active, tw_slack, tw_wait = 0.0, 1.0, 0.0
        if has_next:
            tw_active = float(any(np.isfinite(l) for l in self.tw_latest[self.leg_index:]))
            t_direct = self.time + w.travel_time(self.current_node_idx, next_idx, self.time)
            la = self.latest_arrival[self.leg_index]
            if np.isfinite(la):
                tw_slack = 0.5 + 0.5 * float(np.tanh((la - t_direct) / self.tw_obs_scale))
            tw_wait = _squash(self.tw_earliest[self.leg_index] - t_direct,
                              self.tw_obs_scale / 2.0)

        current_prices = np.zeros(M, dtype=np.float32)
        arrival_prices = np.zeros(M, dtype=np.float32)
        future_prices = np.zeros(M * K, dtype=np.float32)
        detour_dists = np.zeros(M, dtype=np.float32)
        min_charge = np.zeros(M, dtype=np.float32)
        for s in range(M):
            s_global = w.station_global_index(s)
            d_to_s = w.dist(self.current_node_idx, s_global)
            current_prices[s] = pnorm(w.price_at(s, self.time))
            arrival_prices[s] = pnorm(w.price_at(
                s, self.time + w.travel_time(self.current_node_idx, s_global, self.time)))
            for k in range(K):
                future_prices[s * K + k] = pnorm(w.price_at(s, self.time + k + 1))
            if has_next:
                detour = d_to_s + w.dist(s_global, next_idx) - dist_to_next
                detour_dists[s] = detour / max_dist
                # least energy a charge at s must add ("just enough" level)
                b_at_s = self.battery - self.leg_energy_at(
                    self.current_node_idx, s_global, self.leg_index, self.time)
                min_charge[s] = (self.charge_target(s, 0, self.leg_index) - b_at_s) / cap

        reachable = (self.station_mask().astype(np.float32)
                     if has_next else np.zeros(M, dtype=np.float32))

        base = np.array([
            battery_soc,
            progress,
            dist_to_next / max_dist,
            time_norm,
            _squash(rem_energy, 2.0 * cap),
            _squash(shortfall, cap),
            following / max_dist,
            _squash(legs_left, 10.0),
            tw_active,
            tw_slack,
            tw_wait,
        ], dtype=np.float32)
        phys = self._physics_features(has_next) if self.physics_obs else None
        lam = (np.array([_squash(self.time_cost, 10.0)], dtype=np.float32)
               if self.lambda_obs else None)
        if self.station_encoder:
            return self._encoder_obs(base, max_dist, pnorm, current_prices, arrival_prices,
                                     future_prices, detour_dists, min_charge, reachable, phys,
                                     lam)

        parts = [
            np.array([
                battery_soc,
                progress,
                dist_to_next / max_dist,
                time_norm,
                _squash(rem_energy, 2.0 * cap),
                _squash(shortfall, cap),
                following / max_dist,
                _squash(legs_left, 10.0),
                tw_active,
                tw_slack,
                tw_wait,
            ], dtype=np.float32),
            current_prices,
            arrival_prices,
            future_prices,
            detour_dists,
            min_charge,
            reachable,
        ]
        if self.graph_obs:
            parts.append(self._graph_features(max_dist, pnorm))
        if phys is not None:
            parts.extend(phys)
        if lam is not None:
            parts.append(lam)
        obs = np.concatenate(parts)
        return np.clip(obs, 0.0, 1.0).astype(np.float32)
