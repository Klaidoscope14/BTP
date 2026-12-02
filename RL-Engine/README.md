# EVRP RL Engine — fixed-order charging optimizer

The vehicle starts at the depot, must visit a user-given list of customers
**in that exact order** (not necessarily every customer on the map) and then
**return to the depot**, on a map whose distances and station prices are
fully known — and the agent sees that whole map and the whole remaining
route when it decides. Distances are straight lines between any two nodes
(no road network). A reinforcement-learning agent (MaskablePPO)
decides, for each leg, whether to drive straight to the next customer or
detour to a charging station first — and **how much to charge** there — so
that total distance and charging cost are as low as possible, optionally
while meeting each customer's **delivery time window**. An **exact solver**
gives the true optimum on small routes, to measure how close the agent gets.
The shipped model (**v6**) is within 10% of the optimum on short routes and
13–19% cheaper than the best rule-based baseline on long ones. It runs on
maps with any number of charging stations (up to 12), including maps it never
saw in training.
See [PLAN.md](PLAN.md) for the full MDP and results.

## Results at a glance
Averages over the test routes (seeds never used in training). "Best possible"
is the exact solver's proven optimum on the same routes; the current RL agent is
v6. Neither agent ever ran out of battery.

**Short routes** (100 routes of 4–12 customers, `examples/sample_map.json`):

| | Baseline RL | Current RL (v6) | Change | Best possible |
|---|---|---|---|---|
| Average cost per route | $32.42 | $25.16 | −22% | $22.42 |
| Extra cost over the best possible | 44.3% | **10.2%** | 4× closer | 0% |
| Charging stops per route | 3.84 | 3.63 | −5% | 3.39 |
| Time to deliver all orders | 283.7 h | 271.9 h | −4% | 268.9 h |
| Energy per charging stop | 49.0 kWh | 39.1 kWh | −20% | 40.7 kWh |
| Total energy bought | 187.3 kWh | 141.9 kWh | −24% | 139.2 kWh |
| Distance travelled | 418.5 | 402.5 | −4% | 398.0 |
| Average price paid | $0.106/kWh | $0.092/kWh | −13% | $0.075/kWh |
| Battery left unused at the end | 36.2 kWh | 0.4 kWh | almost none | 0.4 kWh |
| Times it ran out of battery | 0 | 0 | — | — |

**Long routes** (50 routes of 25–30 customers, `examples/large_map.json`):

| | Baseline RL | Current RL (v6) | Change | Best possible |
|---|---|---|---|---|
| Average cost per route | $120.69 | $99.77 | −17% | $82.10 |
| Extra cost over the best possible | 47.3% | **21.4%** | 2× closer | 0% |
| Charging stops per route | 12.84 | 14.16 | +10% | 12.78 |
| Time to deliver all orders | 895.2 h | 876.8 h | −2% | 841.1 h |
| Energy per charging stop | 57.5 kWh | 48.4 kWh | −16% | 51.0 kWh |
| Total energy bought | 732.0 kWh | 674.0 kWh | −8% | 642.5 kWh |
| Distance travelled | 1,315 | 1,290 | −2% | 1,238 |
| Average price paid | $0.111/kWh | $0.091/kWh | −18% | $0.070/kWh |
| Battery left unused at the end | 42.8 kWh | 0 | none | 0 |

What changed: the baseline charges more per stop and at higher prices, and
ends routes with energy it paid for but never used. v6 buys close to the
energy the route needs, at cheaper hours. On long routes it makes slightly
*more* stops than the baseline, but smaller and cheaper ones.

Other headline numbers (details in [PLAN.md](PLAN.md)):

| Setting | Agent | Best rule-based | Gap of the agent to the optimum |
|---|---|---|---|
| Unseen maps, 4–12 stations (v6) | 11–19% | 35–50% | trained on one 6-station map |
| City routes, 25–30 stops, ~400 km (v7) | 0.9% | 9.4% | controllable part: 7.0% vs 75.6% |
| City + one-day windows (v7w) | 1.2% | 21.0% | v7 before windows: 2.2% |
| Rush-hour traffic, λ = 0 (v7w) | 3.2% | 15.1% | never trained on traffic |
| Exact solver, Rust vs Python | 1.2 M vs 11 k nodes/s | — | identical answers |

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt pytest    # exact versions (requirements.txt = ranges)
python -m pytest tests -q        # sanity tests, no training needed
```
The scripts can be run from any directory (with the venv active).

**Optional, recommended: the Rust exact solver** (about 100× faster, same results).
Needs a Rust toolchain ([rustup.rs](https://rustup.rs)); then:
```bash
pip install maturin
cd rust/evrp_core && maturin develop --release && cd ../..
```
Without it everything still works: the exact solver falls back to the pure-Python version.

## 1. Describe the map and route
A map is a JSON file — see [examples/sample_map.json](examples/sample_map.json):

```json
{
  "depot":     {"name": "Depot", "x": 0, "y": 0},
  "customers": [{"name": "C01", "x": 12.5, "y": -3.0, "window": [8.0, 20.5]}, ...],
  "stations":  [{"name": "S1", "x": 20, "y": 5, "prices": [24 hourly $/kWh]}, ...],
  "visit_order": ["C02", "C03", "C05", "C13"],
  "params": {"battery_capacity": 100, "consumption_per_dist": 0.6}
}
```
- `visit_order` is the fixed order of customers to visit (any subset).
- `window` is optional: `[earliest, latest]` in hours since 00:00 on day 0
  (the vehicle leaves at 06:00). Early arrivals wait; late ones are penalised
  ($5 + $2 per hour late by default). See [examples/sample_map_tw.json](examples/sample_map_tw.json).
- `prices` is optional; stations without it get a random schedule from `price_seed`.
- `params` is optional; see `WORLD_PARAMS` in [utils/world.py](utils/world.py).
- **Physics (optional, off by default):** a customer `"demand"` (kg) plus
  `params` `load_factor` (extra consumption at full `payload_capacity`),
  `aero_share` / `speed_ref` (consumption grows with speed²), and
  `taper_soc` / `taper_end_rate` (charging slows above that state of charge).
  `service_time` adds hours spent at each customer.
  See [examples/sample_map_physics.json](examples/sample_map_physics.json) and
  the Track 3 section of PLAN.md.
- **Realistic units:** [examples/city_map.json](examples/city_map.json) and
  [examples/city_large_map.json](examples/city_large_map.json) use km, hours
  and $ (a 40 kWh electric van in a city ±12 km across; `CITY_PARAMS` in
  utils/world.py). For random city maps add `--city` to `train.py` or
  `evaluate.py`. The original example maps keep their abstract units.
  `train.py --physics-obs` gives the model inputs for load, charging speed
  and service time (v7); without it a model only sees physics indirectly.
  `--city` also switches random time windows to one-day delivery slots
  (deadline 0.25–1.5 h after a feasible arrival, 1–4 h wide; override with
  `--tw-slack lo,hi` / `--tw-width lo,hi`), and route logs show km.
- **Traffic and the cost of time (Track 4, not yet tested):** a map can
  reference road-network tables (`"network": "file.npz"`, built by
  `utils/traffic.py`); `--traffic synthetic` generates multi-day rush-hour
  traffic for any map. `--time-cost 10` adds $10 per hour of route time to the
  objective; `--lambda-range 0,20` trains one model that takes λ as an input.

[examples/large_map.json](examples/large_map.json) is the sample map grown to
40 customers (same stations and prices) for the 5 → 15 → 30 curriculum. Both
derived maps are rebuilt with `python examples/make_example_maps.py`.

## 2. Train on the known map
The shipped model (v6) uses a shared station encoder (one small network
applied to every station), curriculum 5 → 15 → 30 customers, and windows on
half the routes:
```bash
# v6 -> models/saved_weights/
python train.py --map examples/large_map.json --curriculum 5,15,30 --steps 4000000 \
                --tw-prob 0.5 --envs 8 --subproc --station-encoder --max-stations 12 \
                --encoder deepsets --map-mix 0 --seed 1

# quick experiment: one stage, no windows, plain MLP, from scratch
python train.py --map examples/sample_map.json --min-visit 4 --max-visit 12 --steps 500000
```
v6 takes about 32 minutes per 4M steps on a cloud CPU (~1,250 steps/s); the
plain MLP models (v5 and earlier) train about 3× faster.

**Faster training with the batched Rust env** (station-encoder models only):
`--vec rust` instead of `--subproc` steps all `--envs` environments in one call
of the Rust extension (`envs/rust_vec_env.py`, `evrp_core.BatchEnv`). Episodes
are still generated by the Python env with the same seeds, and the step,
reward, mask and observation are bit-identical to the Python env (tested on
every feature combination), so training gives the same model. Measured on an
8-core laptop, 8 envs, per 32,768 steps (v7/v8 settings):

| | `--subproc` | `--vec rust` | Time saved |
|---|---|---|---|
| City maps, no traffic (v7w) | 15.0 s | 12.5 s | 17% |
| Synthetic traffic + λ input (v8) | 18.5 s | 14.9 s | 19% (28% against the code before the Rust traffic tables) |

The PPO update (~9 s of each) is unchanged; the gain is in collecting
experience (rollout 5.8 → 3.4 s and 9.2 → 5.7 s). Synthetic traffic tables are
built in Rust whenever the extension is built (`utils.traffic.SYNTHETIC_BACKEND`),
for every env type, with bit-identical values. To run many at once
(seeds, variants) on an AWS spot instance, see [cloud/README.md](cloud/README.md).
v5 (`models/archive/v5_whole_graph/`) was trained in two steps: a short-view
model (`--no-graph-obs --save-dir models/experiments/v2_clamp`), then the
whole-graph model warm-started from it (`--init-from models/experiments/v2_clamp`).
Each training episode uses the same map with a random visit order, so the
agent learns to handle whatever order a user gives it later. Useful options:
`--charge-levels 0,0.25,0.5,0.75,1` (charge targets; `1` = full-only),
`--stage-steps` (steps per curriculum stage), `--late-fixed` / `--late-per-hour`,
`--route-horizon 5` (upcoming legs listed one by one in the observation),
`--no-graph-obs` (short view: next two legs only), `--graph-version 1`
(v3's detour-based route summary instead of the default price-based one),
`--no-clamp` (allow charging beyond what the route needs),
`--init-from <model dir>` (warm start from a short-view model),
`--station-encoder` (shared station network; with `--encoder deepsets|attention`,
`--max-stations` slots, and `--map-mix` = share of envs on random maps with
`--station-range` stations).
Checkpoints, `vec_normalize.pkl` and `train_config.json` go to
`models/saved_weights/` (each curriculum stage also gets a `stage<i>_<size>/` folder).

## 3. Run the user's route
```bash
python evaluate.py --map examples/sample_map.json --optimal
python evaluate.py --map examples/sample_map_tw.json --optimal      # with time windows
python evaluate.py --map examples/sample_map.json --order C05,C12,C03,C08 --plot outputs/
```
Prints the cost and the leg-by-leg log (charges, kWh, waits, late arrivals)
for the agent, every baseline and, with `--optimal`, the exact optimum and
each method's gap to it. `--plot` saves route maps and the price heatmap.
The env settings (look-ahead, charge levels, penalties) are read from the
model's `train_config.json`.

## 4. Benchmark
```bash
python evaluate.py --map examples/sample_map.json --random-orders --episodes 100 --optimal \
                   --min-visit 4 --max-visit 12
python evaluate.py --map examples/sample_map.json --random-orders --episodes 100 --tw-prob 1
python evaluate.py --map examples/large_map.json --random-orders --min-visit 25 --max-visit 30
python learning_curve.py --plot outputs/learning_curve.png     # cost vs training steps
```
Test episodes use seeds the training never sees. To compare or choose
between models without touching the test set, add `--validation` (a separate
set of routes). With the Rust solver the exact optimum of a 30-customer route
takes about 4 s on average, so `--optimal` works on long routes too; the Python
solver manages about 14 customers in a second and ~24 in a minute.
`--solver-backend rust|python` picks one explicitly. `--solver-threads N` runs the Rust
search on N threads (same proven optimum, all threads share the best cost found): on
16–18-stop city routes with traffic and λ = 10 it took 6.7 s instead of 18.3 s on 4
cores (2.7×; the hardest route 17.6 s → 6.5 s). `CtrlGap` is the gap
on the cost a charging plan can change (total minus the distance cost of the
direct route), which matters in realistic units where distance dominates. A route that hits
`--optimal-time` is reported as "best found" rather than optimal.

`--jobs N` (or `--jobs 0` for one per core) runs benchmark episodes in parallel
with identical results. Each process needs ~5 s to start (PyTorch + model), so
it pays off for solver-heavy runs (1.8× on 14–16-customer routes with
`--optimal`, more on longer ones), not for quick benchmarks.

Sparse vs dense maps (Track 5): `python benchmarks/density.py --city --half-sizes 8,12,18
--stations 3,6,12 --visit 15 --episodes 30 --jobs 8` sweeps stop density (map size)
and station density and writes a table and heatmaps (`outputs/density*`).
Road networks from SUMO (Track 4): `traffic/build_network.py` (OSM → SUMO),
`traffic/simulate_day.py` (traffic days), `traffic/build_tables.py` (→ `.npz` + map).
`build_tables.py` runs its path searches in Rust (`evrp_core.road_tables`, threads)
when the extension is built: on a 15,000-junction road graph with 49 map nodes a
(day, slot) table takes 0.08 s on one thread and 0.04 s on 8, against 2.0 s with
networkx (24–55× faster); `--backend python` keeps the networkx reference.

Where does the time go? `python benchmarks/profile_engine.py` writes a report
to `outputs/profile/` (environment step, agent inference, training split,
evaluation, solver scaling).

**Which maps a model runs on.** v6 (and every `--station-encoder` model) runs on
any map with up to `--max-stations` (12) stations, listed in any order: every
station goes through the same network, so a new or moved station is just
another row. It still needs the `--lookahead`, `--route-horizon` and
`--charge-levels` it was trained with. Any number of customers is fine.
```bash
python evaluate.py --nc 40 --ns 9 --nv 15 --episodes 50 --optimal   # random 9-station maps
```
Older models (v5 and before) have one input slot per station, so they only run
on maps with the number of stations they were trained with, and on a different
map they read the slots as the old stations; a new set of stations means
retraining them.

Older models are kept in `models/archive/` (`v1_full_charge/` no longer runs;
`v2_partial_charge/`, `v3_graph_detour/` and `v5_whole_graph/` do) and the other trained models in
`models/experiments/` — PLAN.md lists what each one is. Any of them runs with
`evaluate.py --model <dir>/ppo_evrp_final.zip --norm <dir>/vec_normalize.pkl`;
its `train_config.json` tells the env which observation, charge levels and
clamp setting it was trained with.
