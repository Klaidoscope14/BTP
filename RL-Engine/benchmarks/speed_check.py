"""
Quick speed check for the latency work (speed plan in PLAN.md): environment
steps per second with and without traffic, time per action mask, and exact
solver effort on short city routes with a cost of time.

    python benchmarks/speed_check.py            # prints a small table
    python benchmarks/speed_check.py --json out.json

Uses random city maps from validation seeds, so nothing touches the test set.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from envs.evrp_env import VAL_SEED_START, EVRPEnv  # noqa: E402
from utils.world import (CITY_GRID, CITY_TW_OBS_SCALE, CITY_WINDOWS,  # noqa: E402
                         random_map_physics)


def city_env(traffic: str, **kw) -> EVRPEnv:
    return EVRPEnv(num_customers=40, grid_size=CITY_GRID, randomize_world=True,
                   station_range=(3, 10), station_encoder=True, max_stations=12,
                   physics_obs=True, time_windows="random", tw_prob=0.5,
                   tw_obs_scale=CITY_TW_OBS_SCALE, visit_range=(20, 30), traffic=traffic,
                   **{k: list(v) for k, v in CITY_WINDOWS.items()},
                   **random_map_physics(True), seed=0, **kw)


def steps_per_second(env: EVRPEnv, steps: int = 1500) -> dict:
    rng = np.random.default_rng(0)
    env.reset(seed=0)
    t_mask = 0.0
    t0 = time.perf_counter()
    for _ in range(steps):
        env._mask_cache = None          # time a fresh mask (the observation caches it)
        a = time.perf_counter()
        m = env.action_masks()
        t_mask += time.perf_counter() - a
        _, _, done, _, _ = env.step(int(rng.choice(np.flatnonzero(m))))
        if done:
            env.reset()
    dt = time.perf_counter() - t0 - t_mask
    return {"steps_per_s": steps / dt, "ms_per_step": 1000 * dt / steps,
            "ms_per_mask": 1000 * t_mask / steps}


def solver_effort(lam: float, routes: int = 6, backend: str = "auto") -> dict:
    from utils.optimal_solver import solve_optimal
    env = EVRPEnv(num_customers=40, grid_size=CITY_GRID, station_encoder=True, max_stations=12,
                  physics_obs=True, visit_range=(14, 16), traffic="synthetic",
                  time_cost_per_hour=lam, time_windows="off", **random_map_physics(True),
                  world_seed_pool=list(range(VAL_SEED_START, VAL_SEED_START + routes)))
    nodes, secs, proven = 0, 0.0, 0
    for _ in range(routes):
        env.reset()
        r = solve_optimal(env, time_limit=60, backend=backend)
        nodes += r.nodes
        secs += r.seconds
        proven += r.proven
    return {"lambda": lam, "routes": routes, "proven": proven, "nodes": nodes, "seconds": secs}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--json", default=None)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--no-solver", action="store_true")
    args = p.parse_args(argv)
    out = {"env_no_traffic": steps_per_second(city_env("off"), args.steps),
           "env_traffic_lambda": steps_per_second(
               city_env("synthetic", lambda_range=(0, 20), lambda_obs=True), args.steps)}
    if not args.no_solver:
        out["solver_lambda0"] = solver_effort(0.0)
        out["solver_lambda10"] = solver_effort(10.0)
    for k, v in out.items():
        print(f"{k:22s} " + "  ".join(f"{a}={b:.3f}" if isinstance(b, float) else f"{a}={b}"
                                      for a, b in v.items()))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
