"""
Build the derived example maps from sample_map.json:

  large_map.json      the sample map grown to 40 customers. The depot, the 6
                      stations (positions and price schedules) and the first
                      15 customers are copied; 25 extra customers are placed
                      at random in the same area. A model trained on it also
                      fits the sample map (same stations), and it is big
                      enough for the 5 -> 15 -> 30 customer curriculum.

  sample_map_tw.json  the sample map and its visit order, with a delivery
                      time window on every customer of the route. Windows
                      are drawn the same way as random training windows, so
                      they can always be met.

  sample_map_physics.json  the sample map with Track 3 physics: a demand
                      (kg) on every customer, consumption that grows with
                      the load (+30% for a full 1,000 kg van), and charging
                      that slows down above 80% (to 25% power at full).

  city_map.json       realistic units (Track 3): the sample map scaled to a
  city_large_map.json city about 24 km across (1 unit = 1 km), the same
                      stations and price schedules, a demand (kg) on every
                      customer, and the CITY_PARAMS van (40 kWh, 0.22 kWh/km
                      +25% at full payload, 50 kW charging tapering above
                      80%, 35 km/h, 6 min per delivery). city_large_map is
                      large_map scaled the same way, for the curriculum.

    python examples/make_example_maps.py
"""

import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402

from envs.evrp_env import EVRPEnv  # noqa: E402
from utils.world import CITY_PARAMS, load_world, save_world, with_windows  # noqa: E402

EXTRA_CUSTOMERS = 25
SEED = 2024
HALF_SIZE = 40.0
TW_SEED = 7
PHYSICS_SEED = 11
CITY_SCALE = 0.3          # +-40 units -> +-12 km
CITY_SEED = 5
PHYSICS_PARAMS = {"payload_capacity": 1000.0, "load_factor": 0.3,
                  "taper_soc": 0.8, "taper_end_rate": 0.25}


def make_large_map():
    with open(os.path.join(HERE, "sample_map.json")) as f:
        spec = json.load(f)

    rng = random.Random(SEED)
    n0 = len(spec["customers"])
    for i in range(EXTRA_CUSTOMERS):
        spec["customers"].append({
            "name": f"C{n0 + i + 1:02d}",
            "x": round(rng.uniform(-HALF_SIZE, HALF_SIZE), 1),
            "y": round(rng.uniform(-HALF_SIZE, HALF_SIZE), 1),
        })
    names = [c["name"] for c in spec["customers"]]
    spec["visit_order"] = rng.sample(names, 30)

    out = os.path.join(HERE, "large_map.json")
    with open(out, "w") as f:
        json.dump(spec, f, indent=2)
    print(f"Wrote {out}: {len(names)} customers, {len(spec['stations'])} stations, "
          f"visit order of {len(spec['visit_order'])}")


def make_tw_map():
    world = load_world(os.path.join(HERE, "sample_map.json"))
    env = EVRPEnv(fixed_world=world, time_windows="random", seed=TW_SEED)
    windows = np.array([[0.0, np.inf]] * world.num_customers)
    for j, ci in enumerate(world.visit_order):
        windows[ci] = [round(env.tw_earliest[j], 1), round(env.tw_latest[j], 1)]
    out = os.path.join(HERE, "sample_map_tw.json")
    save_world(with_windows(world, windows), out)
    print(f"Wrote {out}: windows on the {len(world.visit_order)} customers of the route")


def make_physics_map():
    with open(os.path.join(HERE, "sample_map.json")) as f:
        spec = json.load(f)
    rng = random.Random(PHYSICS_SEED)
    for c in spec["customers"]:              # 15 customers, under 1,000 kg in all,
        c["demand"] = round(rng.uniform(10.0, 65.0), 1)   # so any visit order fits
    spec.setdefault("params", {}).update(PHYSICS_PARAMS)
    out = os.path.join(HERE, "sample_map_physics.json")
    with open(out, "w") as f:
        json.dump(spec, f, indent=2)
    w = load_world(out)                      # validates payload and ranges
    load = sum(w.demand(i) for i in w.visit_order)
    print(f"Wrote {out}: {load:.0f} kg on the route, payload {w.payload_capacity:.0f} kg")


def make_city_map(src, dst):
    """src scaled to city size, with demands and the CITY_PARAMS van."""
    with open(os.path.join(HERE, src)) as f:
        spec = json.load(f)
    rng = random.Random(CITY_SEED)
    for node in [spec.get("depot", {"x": 0, "y": 0})] + spec["customers"] + spec["stations"]:
        node["x"] = round(node["x"] * CITY_SCALE, 2)
        node["y"] = round(node["y"] * CITY_SCALE, 2)
    for c in spec["customers"]:
        c["demand"] = round(rng.uniform(5.0, 25.0), 1)     # 40 customers stay under 800 kg
    spec["params"] = dict(CITY_PARAMS)
    out = os.path.join(HERE, dst)
    with open(out, "w") as f:
        json.dump(spec, f, indent=2)
    w = load_world(out)
    route = sum(w.dist(a, b) for a, b in zip(
        [w.depot.index] + [w.customers[i].index for i in w.visit_order],
        [w.customers[i].index for i in w.visit_order] + [w.depot.index]))
    print(f"Wrote {out}: {w.num_customers} customers, route of {len(w.visit_order)} "
          f"= {route:.0f} km, {sum(w.demand(i) for i in w.visit_order):.0f} kg")


if __name__ == "__main__":
    make_large_map()
    make_tw_map()
    make_physics_map()
    make_city_map("sample_map.json", "city_map.json")
    make_city_map("large_map.json", "city_large_map.json")
