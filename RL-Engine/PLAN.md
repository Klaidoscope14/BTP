# EVRP RL Engine — Fixed-Order Charging Optimizer

## Problem Reformulation

The customer visit order is **fixed** (provided by the user). The graph (all
node positions, distances, station prices) is **fully known**. The RL agent's
job is to decide the **charging strategy**: between each pair of consecutive
mandatory stops, should the vehicle detour to a charging station? If so,
which one, and **how much should it charge**? Customers may also have
**delivery time windows**.

The graph is a **complete graph with straight-line (Euclidean) distances**:
every node can reach every other node directly. A real road network (edge
list + shortest paths) is out of scope for now; only `World.distance_matrix`
would change if it is added later.

### Why this is still hard
With a fixed customer order of length N, M stations and L charge levels, the
agent faces 1 + M·L choices at each of the N+1 legs. For N=20, M=6, L=5 that
is 31^21 ≈ 2×10^31 strategies. Greedy heuristics leave money on the table
because they don't reason about *future* prices, and with partial charging
and deadlines the interactions between legs get stronger still.

### How the professor's requirements map to the code
| Requirement | Implementation |
|---|---|
| Customers visited in a fixed order | The agent never chooses the next customer, only whether/where/how much to charge on each leg |
| Not all nodes are visited | `visit_order` is any subset of the map's customers |
| Nodes provided by the user | JSON map (`examples/sample_map.json`) with a `visit_order`, or `evaluate.py --order C05,C12,...` |
| Graph is known | Distance matrix and every station's 24-hour price schedule are fixed and given; training uses the same map with random visit orders |
| Whole graph known **to the agent** | The observation includes the map layout (vehicle + station positions), the next 5 legs one by one, and a price-aware summary of the *entire* remaining route: for every station the cheapest price it can reach later on the current battery, and the cheapest price anywhere ahead (`graph_obs=True`, `graph_version=2`) |
| Never buy energy the route can't use | `clamp_to_finish=True`: a charge target never exceeds the energy needed to drive from that station to the end of the route |
| Return to the depot | The depot is always the last mandatory stop: an episode is depot → customers in order → depot, and the return leg is planned like any other (charging allowed on it) |
| RL engine | MaskablePPO (sb3-contrib), `train.py` / `evaluate.py` |
| Partial charging | Action = (station, charge level); level 0 = "just enough" |
| Optimal comparison | Exact branch-and-bound solver, `utils/optimal_solver.py`, `evaluate.py --optimal` |
| Bigger routes step by step | `train.py --curriculum 5,15,30` on `examples/large_map.json` |
| Current model (v5) | Whole-graph agent warm-started from the short-view model (`train.py --init-from`), `models/saved_weights/` |
| Delivery time windows | `"window": [earliest, latest]` per customer; waiting + lateness penalty + time-aware mask |

## Architecture

```
RL-Engine/
├── envs/
│   └── evrp_env.py          # Gymnasium env: fixed-order EVRP (+ shared transition model)
├── utils/
│   ├── world.py             # Map building, JSON load/save, visit orders, windows
│   ├── optimal_solver.py    # Exact branch-and-bound solver for small routes
│   └── visualizer.py        # Route + price plotting
├── examples/
│   ├── sample_map.json      # Example user map + visit order (15 customers)
│   ├── sample_map_tw.json   # Same route with delivery time windows
│   ├── large_map.json       # 40-customer version (same stations) for the curriculum
│   └── make_example_maps.py # Rebuilds the two derived maps
├── models/
│   ├── saved_weights/       # Current model: v5 (+ VecNormalize stats, config, stage models)
│   ├── archive/
│   │   ├── v1_full_charge/      # Full-charge-only model (does not run on the current env)
│   │   ├── v2_partial_charge/   # Partial charging, next-two-legs view, no clamp
│   │   └── v3_graph_detour/     # Whole-graph view organised by detour, no clamp
│   └── experiments/         # Every other trained model (see "Model versions" below)
├── rust/evrp_core/          # Exact solver in Rust (PyO3), same algorithm, ~100x faster
├── benchmarks/profile_engine.py  # Where the time goes (env, agent, training, eval, solver)
├── cloud/                   # Scripts + guide for running many trainings on AWS spot
├── tests/test_engine.py     # Sanity tests (mask safety, solver exactness, windows, clamp, warm start)
├── train.py                 # MaskablePPO training loop (+ curriculum)
├── evaluate.py              # Run trained agent + baselines + optimum, compare
├── learning_curve.py        # Cost / gap to optimum vs training steps
└── PLAN.md                  # This file
```

## MDP Formulation

### Action A_t (Discrete, 1 + M·L)
- 0: proceed directly to the next mandatory stop
- 1 + k·L + l: detour to station k, charge to level l, then proceed

Charge levels (default 0, 0.25, 0.5, 0.75, 1.0) are target battery fractions
on leaving the station. A target is never below **"just enough"** = energy to
reach the next stop + `need` there (see the mask), so level 0 means "charge
the minimum" and 1.0 "charge to full". Detours that would charge nothing are
masked out. Charging takes `kWh / charge_rate` hours at the price of the hour
the vehicle arrives at the station.

**Clamp** (`clamp_to_finish=True`, default): energy left at the depot is worth
nothing, so a target is also capped at the energy needed to drive from that
station straight to the end of the route ("charge to full" becomes "charge as
much as is still useful"). This can only lower the optimum (it did on 38 of
40 test routes, by 2% on average) and stops policies paying for energy they
carry home unused. Models trained before it run with `clamp_to_finish=False`.

### State S_t (flattened vector, every value in [0, 1])
| Component             | Shape  | Description                                       |
|-----------------------|--------|---------------------------------------------------|
| battery_soc           | (1,)   | Current SoC                                       |
| progress              | (1,)   | Fraction of legs completed                        |
| dist_to_next          | (1,)   | Distance to next mandatory stop                   |
| time_of_day           | (1,)   | Current hour mod 24                               |
| remaining_energy      | (1,)   | Energy to finish without detours, squashed x/(x+2·cap) |
| energy_shortfall      | (1,)   | max(0, remaining_energy − battery), squashed      |
| following_leg         | (1,)   | Length of the leg after the next one              |
| legs_left             | (1,)   | Legs still to drive, squashed x/(x+10)            |
| tw_active             | (1,)   | 1 if any remaining stop has a time window         |
| tw_slack              | (1,)   | Slack to the next stop's (tightened) deadline if driven direct, 0.5+0.5·tanh(h/12) |
| tw_wait               | (1,)   | How long the vehicle would wait at the next stop, squashed |
| current_prices        | (M,)   | Price at each station right now                   |
| arrival_prices        | (M,)   | Price at each station when we'd arrive there      |
| future_prices         | (M*K,) | Price at each station for the next K hours        |
| station_detour_dists  | (M,)   | Extra distance for each station detour            |
| min_charge            | (M,)   | kWh a "just enough" charge at each station adds (÷cap) |
| station_valid         | (M,)   | 1 if some charge level at station k is allowed    |
| *Whole-graph view (`graph_obs=True`, `graph_version=2`, default):* | | |
| vehicle_xy            | (2,)   | Vehicle position, scaled to the map's bounding box |
| station_xy            | (2M,)  | Every station's position, same scaling            |
| legs_ahead            | (2H,)  | For each of the next H legs after the current one: length, cheapest station detour on it (0 past the route end) |
| reach_price           | (M,)   | Cheapest price at station k on any remaining leg it can reach **on the current battery** (1 if none) |
| reach_until           | (M,)   | How many legs ahead that is, squashed x/(x+10) |
| reach_detour          | (M,)   | Detour of that leg (÷ max distance) |
| later_price           | (M,)   | Cheapest price at station k on any later leg (any battery) |
| route_summary         | (4,)   | Cheapest later price reachable now; cheapest later price at all; battery left on reaching the former (÷cap); energy still needed after the latter (÷cap) |

Prices along the route use the arrival time estimated by driving direct from
here (charging time and waits are ignored). Total: 11 + 5M + M·K + (2 + 2M +
2H + 4M + 4) = 117 dims for M=6, K=4, H=5; the first 65 are the short view
(`graph_obs=False`). `graph_version=1` (v3) has the same layout but its
per-station summary picks each station's leg by **detour distance**
(best_detour, legs_until_best, price_at_best, energy_to_reach; 113 dims).
The summaries cover the whole remaining route whatever its length, so one
model handles visit orders of any length. Squashing (instead of clipping)
keeps long routes distinguishable for the curriculum.

### Action masking
At reset the env computes, backwards from the depot, `need[j]` — the least
battery the vehicle must have on arriving at stop j to still finish the
route. Charging to full is the most a station can give, so partial charging
doesn't change this table. An action is valid only if it arrives at the next
stop with at least `need`; following the mask never runs the battery flat.

With time windows the env also computes `latest_arrival[j]`: the stop's own
deadline, tightened by the deadlines after it (driving direct, the fastest
way). Among the battery-safe actions, the mask keeps only those that reach
the next stop by `latest_arrival` whenever there are any; otherwise lateness
is unavoidable and all battery-safe actions stay allowed.

### Time windows
`[earliest, latest]` per customer, absolute hours (06:00 day 0 = 6.0). Early
arrival → wait until `earliest`. Late arrival → penalty
`late_penalty_fixed + late_penalty_per_hour · hours_late` ($5 + $2/h).
Windows come from the map (`time_windows="map"`), are drawn per episode
(`"random"`, used in training with `--tw-prob`), or are ignored (`"off"`).
Random windows are built around a feasible reference drive (fastest safe
action each leg), so an on-time plan always exists.

### Reward R_t
- **Step cost:** −(distance cost + charging cost + lateness penalty) of the leg, in $
- **Route completion:** +50
- **Battery death:** −(100 + worst-case cost of the remaining legs), terminal

So the episode return is exactly `50 − objective`, where objective = total
cost + lateness penalties (= total cost without windows). Maximising reward
is the same thing as minimising what `evaluate.py` reports.

### Episode
One episode = one full route execution (depot → customer_1 → ... → customer_N → depot).
The agent makes one decision per leg (N+1 decisions total).

## Exact solver (`utils/optimal_solver.py`)
Depth-first branch and bound over the env's own transition model
(`EVRPEnv.simulate`), so its costs are exactly what the env would charge and
its action set is exactly the agent's (battery-safe actions; it may choose to
be late if that is cheaper, so its optimum is a true lower bound on what the
agent can achieve). Pruning:
- lower bound = cost so far + direct distance cost of the rest of the route
  (detours only add distance) + energy still to buy × cheapest price on the map
- memo on (leg, battery, time); charge levels that collapse to the same
  target are merged
It is checked against plain enumeration in `tests/test_engine.py`. A time
limit returns the best route found (marked not proven).

**Rust version** (`rust/evrp_core`, used automatically when built): a line-by-line
port of the transition model and this search, with floating-point operations
in the same order. On 145 random test routes (windows, clamp on/off, full-only
charging, random maps, mid-route starts) it returns the same optimal cost,
visits **exactly the same number of search nodes**, and its plan replays in the
Python env at the same cost. It searches ~1.2M nodes/s against ~11k for Python:
30-customer routes are proven optimal in ~4 s on average (Python: 44 s at 24).

Finding while building it: if detours that charge nothing were allowed, the
optimum would sometimes drive through a station just to arrive at a cheaper
hour — i.e. *waiting for cheap prices* has value. The mask forbids those
detours.

## Baselines (for comparison)
All baselines follow the same action mask as the agent, so none of them ever
runs out of battery, and they skip charging when the rest of the route can
be finished on the current battery. They charge as full as the mask allows
(with the clamp: as full as is still useful).
1. **Charge when forced:** go direct; charge at the nearest station only when the mask forbids going direct
2. **Greedy nearest:** charge at nearest valid station when battery < 30%
3. **Greedy cheapest:** charge at the valid station with the lowest price at arrival when battery < 30%
4. **Smart rule-based:** threshold rule + opportunistic charging when a station is < 65% of the average price, picking the station with the lowest detour + charge cost

## Training Plan
- Algorithm: MaskablePPO (sb3-contrib), MlpPolicy [256, 256], VecNormalize
- Known-map mode (`--map`): the graph is fixed; every episode samples a new
  visit order (random subset of customers, random order)
- Curriculum (`--curriculum 5,15,30`): stage i trains on routes of
  ⌈0.5·size⌉..size customers; the same network and normalisation statistics
  carry over between stages; steps split in proportion to stage size
- Time windows on a fraction of training routes (`--tw-prob 0.5`), so one
  model handles routes with and without windows
- Random-map mode: a new synthetic map every episode
- **Warm start** (`--init-from <model dir>`): copy a trained short-view model
  into the bigger whole-graph network. Its weights are copied, first-layer
  weights for the 52 extra inputs start at zero, observation statistics are
  copied for the shared inputs (and estimated from a short rollout for the
  new ones), so before any training the new model acts exactly like the
  source (checked on every validation set, and by a unit test). Training
  then only has to learn what the extra inputs add.
- Seeds are split so training never sees evaluation or test episodes:
  training maps use seeds 0–999,999, the EvalCallback uses 2,000,000+,
  `evaluate.py` / `learning_curve.py` use 3,000,000+ (test), and
  `evaluate.py --validation` uses 4,000,000+. Models are **chosen** on the
  validation routes and **reported** on the test routes.
- Many runs at once on AWS spot instances: see `cloud/README.md`.

## Results

### Model versions
| Version | What it sees / does | Where |
|---|---|---|
| v1 | Full charge only | `models/archive/v1_full_charge/` |
| v2 | Partial charging; next two legs only (65 inputs) | `models/archive/v2_partial_charge/` |
| v3 | + whole graph, summarised by detour distance (113) | `models/archive/v3_graph_detour/` |
| v4 | + whole graph, summarised by price (117) | `models/experiments/v4_*` |
| v2 + clamp | v2 retrained with the clamp | `models/experiments/v2_clamp/` (+ `v2c_s1`, `v2c_s2`) |
| v4 + clamp | v4 retrained with the clamp | `models/experiments/v4_clamp/` (+ `v4c_s1`, `v4c_s2`) |
| **v5** (current) | v4 + clamp, **warm-started from v2 + clamp**, curriculum, seed 1 | `models/saved_weights/` (other seed: `experiments/warm_cur_s42`) |

All were trained with `--map examples/large_map.json --curriculum 5,15,30
--steps 2000000 --tw-prob 0.5 --envs 8`. v5 is built in two steps:
```bash
python train.py --map examples/large_map.json --curriculum 5,15,30 --steps 2000000 \
    --tw-prob 0.5 --envs 8 --subproc --no-graph-obs --save-dir models/experiments/v2_clamp
python train.py --map examples/large_map.json --curriculum 5,15,30 --steps 2000000 \
    --tw-prob 0.5 --envs 8 --subproc --init-from models/experiments/v2_clamp --seed 1
```

### Test results (held-out routes, clamp on for every method)
Short routes (sample map, 4–12 customers, 100 routes; gap = mean extra cost
over the exact optimum of each route):

| Method | Cost, no windows | Gap | Cost, windows | Gap | Late |
|---|---|---|---|---|---|
| Optimal (exact) | $22.42 | 0% | $25.53 | 0% | 0.1% |
| **PPO v5** | **$26.24** | **16.0%** | **$32.75** | **25.3%** | 0.2% |
| PPO v2 + clamp | $27.82 | 21.3% | $36.34 | 36.8% | 1.0% |
| PPO v4 + clamp | $31.32 | 37.9% | $39.01 | 48.4% | 1.5% |
| Smart rule-based | $30.89 | 35.4% | $38.05 | 47.0% | 1.0% |
| Greedy cheapest | $34.01 | 48.1% | $40.33 | 50.4% | 1.0% |
| Charge when forced | $43.96 | 84.3% | $45.49 | 67.9% | 0.5% |

Long routes (large map, 25–30 customers, 50 routes; too long to solve exactly):

| Method | Cost, no windows | Cost, windows |
|---|---|---|
| **PPO v5** | **$102.49** | **$119.81** |
| PPO v4 + clamp | $103.76 | $121.41 |
| PPO v2 + clamp | $110.02 | $122.50 |
| Smart rule-based | $123.77 | $134.49 |
| Greedy cheapest | $142.38 | $152.28 |
| Charge when forced | $186.80 | $188.95 |

With the Rust solver every long route is now solved to proven optimality
(50/50 in each set), so the long-route gap can be measured:

| Long routes, gap to optimum | No windows | Windows |
|---|---|---|
| Optimal (exact) | $82.10 (0%) | $91.30 (0%) |
| **PPO v5** | $102.49 (**25.0%**) | $119.81 (**30.9%**) |
| Smart rule-based | $123.77 (51.2%) | $134.49 (48.1%) |
| Greedy cheapest | $142.38 (73.3%) | $152.28 (67.3%) |

v5 closes about half of the gap the best rule-based method leaves on long
routes; there is still a lot of room.

(Before the clamp the baselines and optimum were higher — e.g. optimum $22.80,
smart rule-based $35.33 on short routes — so these tables are not comparable
with older numbers.)

### Seed check (validation routes, cost; 3 seeds for v2/v4 + clamp, 2 for warm starts)
| Model | Short | Short + windows | Long | Long + windows |
|---|---|---|---|---|
| v2 + clamp | 28.60 / 28.08 / 28.35 | 32.40 / 32.20 / 32.99 | 112.87 / 113.47 / 109.94 | 123.88 / 164.23 / 126.40 |
| v4 + clamp | 31.58 / 29.14 / 29.69 | 36.18 / 37.41 / 36.32 | 103.48 / 103.51 / 103.81 | 121.20 / 122.18 / 121.99 |
| warm start + curriculum (v5 = seed 1) | 26.12 / **26.59** | 33.31 / **33.49** | 104.14 / **103.94** | 124.46 / **123.70** |
| warm start, mixed lengths 3–30 | 26.53 / 26.29 | 32.61 / 32.85 | 106.65 / 106.14 | 124.68 / 126.34 |

v5 was chosen on these validation numbers (seed 1 has the lower total). It is
the best model on short routes and close to the best on long ones; the one
validation set where v2 + clamp stays ahead is short routes with windows
(about 3%), though on the test routes v5 wins that set clearly. One v2 + clamp
seed fails on long routes with windows ($164), which is why several seeds matter.

### How we got from v2 to v5
1. **v3 (whole graph by detour):** no gain at 2M steps (short-route gap 48% vs
   v2's 27%); with 4M steps it roughly ties v2.
2. **v4 (whole graph by price):** about 6% cheaper than v2 on long routes, but
   worse on short ones. Diagnosis: it pays the lowest price per kWh of any
   model but **overbuys** — 200 kWh per short route vs v2's 154, ending with
   34 kWh unused vs 10 — and makes extra detours. Training longer (4M) or on
   mixed route lengths did not fix it.
3. **Clamp:** removes the waste for every method; v4 + clamp beats old v2 on 3
   of 4 sets, but v2 + clamp improves too and stays better on short routes.
4. **Warm start:** start v4 + clamp from v2 + clamp's weights so it begins with
   v2's short-route behaviour and learns to use the whole-route view on top.
   That model (v5) beats v2 + clamp on short routes and keeps v4's long-route
   advantage.

The eight runs of the seed check and warm starts ran together on one AWS
spot instance (c8g.48xlarge) in about 16 minutes for about $0.60;
see `cloud/README.md`.

## Performance (Track 1)
Measured with `benchmarks/profile_engine.py` on an 8-core Apple laptop
(report in `outputs/profile/`):

| Part | Measured | Consequence |
|---|---|---|
| Environment step (mask + step + observation) | 0.20 ms | Not the bottleneck (below) |
| Agent planning a 25–30-customer route | 14 ms (0.5 ms/decision) | Already instant |
| Training | 3,500 steps/s ≈ 9.5 min per 2M steps; 62% rollout, 38% PPO update | — |
| One rollout step (8 envs) | 1.8 ms: env step in workers + pipe traffic 1.24, policy forward 0.37, mask round trip 0.18 | Env *compute* is ~0.2 ms of it |
| Evaluation episode | 6–14 ms per method | Process start-up (~5 s) dominates short benchmarks |
| Exact solver (Python) | ~11k nodes/s; 24 customers 44 s mean, 98 s max | **Bottleneck** |
| Exact solver (Rust) | ~1.2M nodes/s; 24 customers 0.46 s, 30 customers 3.8 s | ~100× faster, same search |

What was done:
1. **Profiling harness** (`benchmarks/profile_engine.py`), rerun after each change.
2. **Parallel evaluation** (`evaluate.py --jobs N`): identical results (tested);
   1.8× on a solver-heavy benchmark, no gain on quick ones (start-up cost).
3. **Rust exact solver** (`rust/evrp_core`, PyO3 + maturin) with automatic
   fallback to Python; equivalence tests; long routes now solvable exactly.
4. **Faster environment (Numba / Rust): not done, on purpose.** The
   environment's own computation is about 0.2 ms of a 1.8 ms rollout step, so
   even an infinitely fast env would save under ~7% of training time. Most of
   the rollout is inter-process traffic and the policy network; training is
   sped up instead by running many runs at once on AWS (`cloud/`).

### Earlier results (before the clamp)
Old full-charge model (v1, 300k steps) on its own benchmark (30 routes,
7–15 customers): $42.37; v2 on the same routes: $40.07 (optimum
$30.65).

**Longer training** (`learning_curve.py`, measured on v2): on short routes the gap falls from
54% at 200k steps to ≈29% by 400k and then stays flat (28–36%) up to 2M —
the last stage trains only on 15–30-customer routes, so short-route cost
drifts slightly. On 25–30-customer routes cost falls from $159 (200k) to
$109 (800k) and then barely moves without windows ($109 at 2M), while with
windows it keeps improving slowly ($124 → $120). So 2M steps buys little over
~1M; the remaining ~30% gap needs something other than more steps (a bigger
network / longer look-ahead, or reward shaping).

**Curriculum vs none** (measured on v2; control: same 2M steps, routes 3–30 from the start,
`models/experiments/no_curriculum/`): small but consistent edge for the
curriculum — short-route gap 27.2% vs 30.7% (no windows), 33.4% vs 34.9%
(windows); 30-customer routes $109.8 vs $111.4 (no windows), $122.5 vs $122.8
(windows).
