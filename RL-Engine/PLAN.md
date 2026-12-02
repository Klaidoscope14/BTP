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
| Current model (v6) | Shared station encoder: every station goes through the same small network, so one model runs on maps with any number of stations (up to 12) in any order (`train.py --station-encoder`), `models/saved_weights/` |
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
│   ├── saved_weights/       # Current model: v6 (+ VecNormalize stats, config, stage models)
│   ├── archive/
│   │   ├── v1_full_charge/      # Full-charge-only model (does not run on the current env)
│   │   ├── v2_partial_charge/   # Partial charging, next-two-legs view, no clamp
│   │   ├── v3_graph_detour/     # Whole-graph view organised by detour, no clamp
│   │   └── v5_whole_graph/      # Previous model: whole graph by price, clamp, warm start
│   └── experiments/         # Every other trained model (see "Model versions" below)
├── policies/
│   └── station_encoder.py   # v6 policy: shared per-station network (DeepSets / attention)
├── rust/evrp_core/          # Exact solver in Rust (PyO3), same algorithm, ~100x faster
├── benchmarks/profile_engine.py  # Where the time goes (env, agent, training, eval, solver)
├── cloud/                   # AWS spot: cloud_jobs.sh (train + evaluate), cloud_eval.sh (evaluate only)
├── tests/test_engine.py     # Sanity tests (mask safety, solver exactness, windows, clamp, warm start,
│                            #   station slots, permutation invariance)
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

### Station-encoder layout (v6, `station_encoder=True`)
The same features, regrouped so that every station is one row:

    [ global (27) | slot 0 (16) | slot 1 (16) | ... | slot 11 (16) ]

- **global** = the 11 base values, vehicle (x, y), the next H=5 legs (2 each)
  and the 4-value route summary.
- **each slot** = current price, arrival price, next K=4 hourly prices, detour,
  "just enough" charge, valid, station (x, y), reach price, reach legs ahead,
  reach detour, later price, and a *present* flag (1 = real station,
  0 = padding).

There are `max_stations=12` slots (219 inputs). A map with fewer stations
leaves the extra slots empty, and their actions are always masked out. The
action space is 1 + 12·L whatever the map. Every feature is already in [0, 1],
so observation normalisation is switched off: per-slot statistics would make
the model depend on which slot a station sits in.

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
| v5 | v4 + clamp, **warm-started from v2 + clamp**, curriculum, seed 1 | `models/archive/v5_whole_graph/` (other seed: `experiments/warm_cur_s42`) |
| **v6** (current) | Same information as v5, but through a **shared station encoder** (DeepSets), 12 station slots, known map, 4M steps, seed 1 | `models/saved_weights/` (run 2 name: `enc_ds_known_s1`) |
| v6 variants | Encoder also trained on random maps with 3–10 stations (`enc_ds_s1/s2`), attention encoder (`enc_att_s1/s2`) | `models/experiments/enc_*` |

v1–v5 were trained with `--map examples/large_map.json --curriculum 5,15,30
--steps 2000000 --tw-prob 0.5 --envs 8`. v5 is built in two steps:
```bash
python train.py --map examples/large_map.json --curriculum 5,15,30 --steps 2000000 \
    --tw-prob 0.5 --envs 8 --subproc --no-graph-obs --save-dir models/experiments/v2_clamp
python train.py --map examples/large_map.json --curriculum 5,15,30 --steps 2000000 \
    --tw-prob 0.5 --envs 8 --subproc --init-from models/experiments/v2_clamp --seed 1
```
v6 is trained from scratch in one step:
```bash
python train.py --map examples/large_map.json --curriculum 5,15,30 --steps 4000000 \
    --tw-prob 0.5 --envs 8 --subproc --station-encoder --max-stations 12 \
    --encoder deepsets --map-mix 0 --seed 1
```

### Test results (held-out routes, clamp on for every method)
Short routes (sample map, 4–12 customers, 100 routes; gap = mean extra cost
over the exact optimum of each route):

| Method | Cost, no windows | Gap | Cost, windows | Gap | Late |
|---|---|---|---|---|---|
| Optimal (exact) | $22.42 | 0% | $25.53 | 0% | 0.1% |
| **PPO v6** | **$25.16** | **10.2%** | **$31.49** | **20.8%** | 0.2% |
| PPO v5 | $26.24 | 16.0% | $32.75 | 25.3% | 0.2% |
| PPO v2 + clamp | $27.82 | 21.3% | $36.34 | 36.8% | 1.0% |
| PPO v4 + clamp | $31.32 | 37.9% | $39.01 | 48.4% | 1.5% |
| Smart rule-based | $30.89 | 35.4% | $38.05 | 47.0% | 1.0% |
| Greedy cheapest | $34.01 | 48.1% | $40.33 | 50.4% | 1.0% |
| Charge when forced | $43.96 | 84.3% | $45.49 | 67.9% | 0.5% |

Long routes (large map, 25–30 customers, 50 routes; too long to solve exactly):

| Method | Cost, no windows | Cost, windows |
|---|---|---|
| **PPO v6** | **$99.77** | **$117.16** |
| PPO v5 | $102.49 | $119.81 |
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
| **PPO v6** | $99.77 (**21.4%**) | $117.16 (**28.7%**) |
| PPO v5 | $102.49 (25.0%) | $119.81 (30.9%) |
| Smart rule-based | $123.77 (51.2%) | $134.49 (48.1%) |
| Greedy cheapest | $142.38 (73.3%) | $152.28 (67.3%) |

v6 closes more than half of the gap the best rule-based method leaves on long
routes; there is still a lot of room.

**Maps the model never saw** (random 40-customer maps, routes of 15 customers,
50 routes per column, test seeds; every route solved to proven optimality).
v5 has exactly 6 station slots, so it runs only on the 6-station maps:

| Gap to optimum | 4 stations | 6 stations | 8 stations | 12 stations |
|---|---|---|---|---|
| Optimal (exact) | $44.91 | $42.78 | $40.99 | $40.56 |
| **PPO v6** | **19.0%** | **17.8%** | **15.7%** | **10.9%** |
| PPO v5 | — | 29.2% | — | — |
| Smart rule-based | 50.2% | 47.8% | 41.3% | 35.1% |
| Greedy cheapest | 69.4% | 60.5% | 52.6% | 41.6% |

v6 was trained on one 6-station map only, yet it keeps most of its edge on
maps with other layouts and other station counts. With more stations the gap
shrinks for every method: there is almost always a cheap station near the
route.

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

## Track 2: shared station encoder (v6)

### Why
Up to v5 the network had one input slot per station. A 6-station model only
runs on 6-station maps, and on a different 6-station map it reads the slots as
the old stations. A new set of stations meant retraining.

### How (`policies/station_encoder.py`)
```
global features ─► glob MLP ────────────────────────────────┐
station rows ─► shared station MLP ─► embeddings ─► mean + max over real stations
                    (attention variant: one self-attention layer first)   │
                                                                          ▼
                          trunk_pi ─► context ─► "go direct" score
                               context + each station's embedding
                                 ─► shared head ─► that station's charge-level scores
                          trunk_vf ─► value
```
Every station goes through the **same** network, and pooling ignores order, so:
- permuting the stations permutes the station scores the same way and leaves
  the value and the "go direct" score unchanged (unit test with
  `utils.world.permute_stations`);
- padded slots are ignored by pooling and attention, and their actions are
  masked, so one model runs on maps with 1–12 stations.

### Runs (AWS run 2: 5 models × 4M steps, curriculum 5,15,30, windows on half the routes)
| Model | Encoder | Training maps |
|---|---|---|
| `enc_ds_known_s1` → **v6** | DeepSets | known map only (`--map-mix 0`) |
| `enc_ds_s1`, `enc_ds_s2` | DeepSets | half the envs on random maps with 3–10 stations (`--map-mix 0.5`) |
| `enc_att_s1`, `enc_att_s2` | self-attention | half on random maps |

Validation routes (cost, used for choosing; v5 for reference):

| Model | Short | Short + windows | Long | Long + windows | Sum |
|---|---|---|---|---|---|
| v5 | 26.59 | 33.49 | 103.94 | 123.70 | 287.72 |
| **enc_ds_known_s1 (v6)** | 25.70 | 31.34 | 100.08 | **120.18** | **277.30** |
| enc_ds_s2 | 25.75 | **30.74** | 100.59 | 122.04 | 279.08 |
| enc_att_s1 | 25.62 | 30.96 | 102.39 | 122.18 | 281.15 |
| enc_att_s2 | 25.91 | 31.96 | 102.73 | 120.70 | 281.30 |
| enc_ds_s1 | **25.58** | 33.15 | **99.37** | 126.66 | 284.76 |

v6 has the lowest total. Test routes (gap to the exact optimum; AWS run 3):

| Model | Short | Short + windows | Long | Long + windows | 4 / 6 / 8 / 12 stations |
|---|---|---|---|---|---|
| **v6** | **10.2%** | **20.8%** | 21.4% | **28.7%** | 19.0 / 17.8 / 15.7 / 10.9% |
| enc_ds_s1 | 11.3% | 22.7% | **18.9%** | 29.1% | 20.6 / **14.8** / 16.1 / **10.2%** |
| enc_ds_s2 | 11.3% | 23.4% | 20.3% | 29.7% | 21.3 / 17.4 / **14.3** / 10.9% |
| enc_att_s2 | 12.7% | 22.3% | 21.2% | 29.3% | 20.7 / 20.0 / 13.9 / 13.5% |
| enc_att_s1 | 14.0% | 22.4% | 22.0% | 36.6% | 22.2 / 16.8 / 15.0 / 12.0% |
| v5 | 16.0% | 25.3% | 25.0% | 30.9% | — / 29.2 / — / — |

### Findings
1. **Every encoder model beats v5** on every test set except one (attention
   s1 on long routes with windows). The best gains are on short routes:
   16.0% → 10.2% gap.
2. **The architecture does the generalising, not the random maps.** v6 never
   saw a map other than the known one, yet on random maps with 4–12 stations
   it is within about 1–2 points of the models that trained on random maps.
3. **Attention adds nothing** here and trains about 20% slower (~1,000 vs
   ~1,250 env steps/s). With at most 12 stations, mean + max pooling already
   lets the network compare stations.
4. Encoder training is slower than the plain MLP (~1,250 vs ~3,500 steps/s):
   4M steps take about 32 minutes per model on AWS.

### Caveats and controls (AWS run 4)
v6 trained for 4M steps from scratch. v5 trained for 2M steps on top of a
2M-step v2 + clamp. To separate the architecture from the training budget,
run 4 trains:
- `enc_ds_known_2M_s1`: the v6 recipe with 2M steps;
- `v5_4M_s1`: the v5 recipe (warm start from v2 + clamp) with 4M steps;
- `enc_ds_known_s2`: a second seed of v6.

Results (run 4: c8g.24xlarge, 3 trainings in 44 min, test sets with the
exact optimum, every route proven optimal):

| Test gap to optimum | Steps | Short | Short + windows | Long | Long + windows | 6 stations (random) |
|---|---|---|---|---|---|---|
| v5 recipe | 2M (+2M v2) | 16.0% | 25.3% | 25.0% | 30.9% | 29.2% |
| v5 recipe (`v5_4M_s1`) | 4M (+2M v2) | 14.7% | 22.8% | 25.6% | 30.4% | 31.9% |
| encoder (`enc_ds_known_2M_s1`) | 2M | 12.6% | 20.9% | 20.9% | 27.9% | 16.9% |
| **v6** (encoder, seed 1) | 4M | **10.2%** | 20.8% | 21.4% | 28.7% | 17.8% |
| encoder, seed 2 (`enc_ds_known_s2`) | 4M | 10.8% | **20.2%** | **19.4%** | **27.4%** | 17.9% |

Validation cost (sum of the four sets): v6 277.30, seed 2 277.26, 2M encoder
274.49, v5 at 4M 284.66.

- **The gain is the architecture, not the extra steps.** Doubling v5's
  budget barely moves it (long routes get slightly worse), while the encoder
  at v5's 2M budget already beats v5-at-4M on every test set.
- **Seeds agree:** the two 4M encoder seeds are within 2 points of each other
  on every set, much tighter than the v2 seeds were (one failed at $164).
- **4M vs 2M for the encoder is a wash** (short routes gain about 2 points,
  the rest moves by under 1). The 2M model even has the lowest validation
  total, so for future encoder runs 2M steps is enough.

## Track 3: richer physics (plan)

### Goals
1. **Energy that depends on load and speed.** A full van uses more energy
   per unit distance than an empty one, and driving faster costs more
   (aerodynamic drag grows with v²).
2. **Non-linear charging.** Full power up to about 80% state of charge, then
   tapering towards full. "Charge to full" becomes slow, which changes which
   charge level is worth buying under time windows and hourly prices.
3. (Partial charging is already done.)

### Model
Per-unit-distance consumption on leg j (the leg that ends at stop j):

    rate[j] = consumption_per_dist · f_load(load[j]) · f_speed(v)
    f_load(L)  = 1 + load_factor · L / payload_capacity
    f_speed(v) = (1 − aero_share) + aero_share · (v / speed_ref)²

- `load[j]` = total demand of the customers still to be served when driving
  leg j (customer `"demand"` in the map, default 0). The visit order is fixed,
  so every leg's load, and so its rate, is **known at reset**. A detour to a
  station on leg j carries leg j's load.
- `v` is the vehicle's speed (`speed`). `speed_ref` is the speed at which
  `consumption_per_dist` was measured (default: `speed`). Until Track 4 gives
  each leg its own traffic speed, `f_speed` is one constant per map, used to
  compare driving speeds. The formula needs no physical units.

Charging power, with knee `B = taper_soc · capacity`:

    P(b) = charge_rate                                           for b < B
    P(b) = charge_rate · (1 − (1 − taper_end_rate) · (b − B) / (capacity − B))   for b ≥ B

The time to charge from b0 to b1 is ∫ db / P(b): linear below the knee, a
logarithm above it (closed form, no numerical integration).

**Defaults reproduce the current model exactly:** `load_factor = 0`,
`aero_share = 0`, `taper_soc = 1`. Every float is then bit-for-bit what it was
before, so all trained models, tests and published numbers stay valid.

### What stays exact, and why
- **Mask safety:** `need[j]` (the least battery on arriving at stop j) is
  computed backwards with each leg's own rate. Loads depend only on the fixed
  order, so the table is still exact and the mask still never strands the
  vehicle.
- **Charge targets and the clamp:** "just enough" and "energy to finish" use
  per-leg rates through a table `e_station_to_end[j, s]`.
- **Exact solver:** same search. The lower bound is distance cost plus energy
  still to buy × cheapest price, with energy summed per leg; detours still only
  add energy, so it remains a valid bound. Non-linear charging only changes
  times (prices and windows), which the search already reads from `simulate`.

### Integration (one source of truth)
| Where | Change |
|---|---|
| `utils/world.py` | New params in `WORLD_PARAMS`; customer `demand`; `World.leg_rates()` (per-leg rate for the visit order); `World.charge_time(energy, start)` with the taper; payload check in `validate()`; JSON load/save |
| `envs/evrp_env.py` | `self.leg_rate` at reset; every energy computation goes through it (`simulate`, `charge_target`, `_compute_min_battery`, the observation); per-leg energy tables for the clamp and the route summaries |
| `utils/optimal_solver.py` | Python solver: per-leg lower bound; the Rust problem dict carries `rates`, `e_station_to_end`, `e_suffix` and the taper parameters |
| `rust/evrp_core` | Same changes, with floating-point operations in the same order |
| `tests/` | Defaults give bit-identical results; Rust = Python with physics on; mask safety with loads; charge-time formula against numerical integration; payload validation |
| `examples/` | `sample_map_physics.json` (demands, load factor, taper); `city_map.json`, `city_large_map.json` (realistic units) |
| Training | Random maps can draw demands (`--demand-range`); optional observation inputs (current load, taper knee) for a physics-aware model (v7) |

### Phases
1. **Core model** (World + env + Python solver), defaults unchanged, tests. **Done.**
   A snapshot of 724 values (every observation, mask, baseline return and
   solver result, Python and Rust, on 104 routes) is bit-identical before and
   after with the physics off.
2. **Rust port** + equivalence tests with physics on. **Done.** With physics
   on, Rust and Python give the same optimum and visit the same number of
   search nodes, from the start and from mid-route.
3. **Maps and CLI.** **Done:** `examples/sample_map_physics.json`,
   `city_map.json`, `city_large_map.json`, service time, random-map demands
   and physics (`EVRPEnv(demand_range=..., world_params=...)`), and
   `--city` / `--demand-range` / `--world-params` in `train.py` and
   `evaluate.py`.
4. **Physics inputs (v7) and the controllable-cost gap.** **Done** (below).
   **Next:** train v7 on AWS and compare it with v6 zero-shot on the city
   test sets.

   First look, before any physics training (30 test routes, 4–12 customers,
   windows on): v6 zero-shot is 20.6% above the optimum on the physics map
   (16.4% on the original map), against 43.0% for smart rule-based.
5. **Experiments (AWS):** v6 zero-shot on physics maps (does it still beat the
   baselines when it can't see load?), then a physics-aware v7 trained with
   load in the observation; test-set gaps to the exact optimum. **Done**
   for the original windows (run 5, results below).
6. **One-day time windows and the km label.** **Code done, not yet tested**
   (testing is deferred until the other tracks are integrated); see
   "One-day time windows" below. v7 must be retrained with them.
7. **Docs and results.** **Done** for run 5 (this section); to be extended
   after the v7 retrain with one-day windows.

### One-day time windows (code done, testing deferred)
The random windows were built for the old multi-day routes: a deadline 0.5–6 h
after a feasible reference arrival and a window 4–16 h wide. A city route
lasts about a working day, so with `--city` (in `train.py` and
`evaluate.py`) windows are delivery slots:

| | Deadline after the reference arrival | Window width | Observation scale |
|---|---|---|---|
| Original (default) | 0.5–6 h | 4–16 h | 12 h |
| City (`--city`) | 0.25–1.5 h | 1–4 h | 2 h |

- Windows are still built around a feasible reference drive, so an on-time
  plan always exists.
- `--tw-slack lo,hi` and `--tw-width lo,hi` override either range.
- `tw_obs_scale`: the slack and waiting inputs are squashed with
  tanh(h / scale) and h / (h + scale / 2). With 12 h, slots an hour apart
  looked almost the same to the model, so city models use 2 h. It is saved in
  the model's `train_config.json`; older models keep 12 h and are unchanged.
- In `evaluate.py`, `--city` samples city windows for any model but keeps the
  model's own observation scale (so v6 zero-shot reads them as it was
  trained to).

**Distance unit.** A map's `params.unit` (`"u"` by default, `"km"` in
`CITY_PARAMS` and the city maps) is printed in route logs instead of a bare
"u".

### Physics inputs (`physics_obs=True`, `train.py --physics-obs`)
v6 sees the physics only indirectly: its energy features already use the
per-leg rates. v7 also gets, all in [0, 1]:

| Input | Where | Meaning |
|---|---|---|
| load | global | load carried on the current leg ÷ payload |
| extra consumption | global | this leg's rate ÷ base rate − 1 |
| taper knee, taper end rate | global | where charging slows down and how much (1, 1 = linear) |
| time to full | global | hours to charge from the current battery to full, squashed x/(x+1) |
| service time | global | hours per stop, squashed x/(x+0.25) |
| service still to do | global | service hours left on the route, squashed x/(x+4) |
| charge time | per station | hours a "just enough" charge would take there, squashed x/(x+0.5) |

That is 7 global inputs and 1 per station (encoder: before the present flag,
which stays last), so permutation invariance is kept (tested). Off by
default; older models are unchanged. Also on maps with a service time, the
price-arrival estimates in the route summary now add the service time of the
stops on the way (every observation is unchanged when service time is 0).

### Controllable-cost gap (`CtrlGap` in `evaluate.py --optimal`)
With a fixed visit order, the distance cost of driving the route direct is
the same for every plan. In realistic units it is most of the cost, so the
normal gap looks small. `CtrlGap` compares only the rest (charging, detours,
lateness): Σ(method − route distance cost) ÷ Σ(optimum − route distance cost)
− 1, over the proven episodes. It is a ratio of totals, so routes where the
optimum spends nothing don't divide by zero. Example (6 test routes of 25–30
stops on `city_large_map.json`, v6 zero-shot):

| Method | Gap | CtrlGap |
|---|---|---|
| v6 zero-shot | 3.9% | 28.7% |
| Smart rule-based | 12.1% | 90.1% |
| Greedy cheapest | 14.7% | 111.3% |
| Charge when forced | 43.0% | 335.2% |

The cloud summaries now print both, e.g. `24.60 (3.8%, ctrl 28.7%)`.

### Realistic units (decided: Track 3 runs in km, hours and $)
The original maps use abstract units: 1.5 units/h makes a 30-customer route
last about 36 days, so the 24-hour price cycle repeats many times per route.
Track 3 switches to a realistic **city scenario** (`CITY_PARAMS` in
`utils/world.py`):

| Quantity | Value | Why |
|---|---|---|
| Distance unit | 1 km | the example layouts scaled by 0.3: a city ±12 km |
| Speed | 35 km/h | city average including stops at lights |
| Battery | 40 kWh usable | small electric delivery van |
| Consumption | 0.22 kWh/km empty, +25% at the full 800 kg payload | typical small eVan |
| Charging | 50 kW DC, tapering above 80% to 30% power | typical DC fast-charge curve |
| Running cost | $0.06/km | EV van maintenance and tyres (driver time not costed) |
| Service | 6 min per delivery | unloading; starts once the window opens |
| Demand | 5–25 kg per customer (example maps), 5–45 kg (random maps) | parcels |
| Prices | unchanged hourly schedules, $0.06–0.40/kWh | now one price cycle per route |

**Assumption (decided): the van leaves the depot fully charged** (charged
overnight at the depot). En-route charging only tops up what the route needs
beyond one battery.

**Service time** (`service_time`, a new model parameter): after arriving (and
waiting for the window), the vehicle spends that long at the customer. Lateness
is judged on arrival. The tightened deadlines (`latest_arrival`) and the
reference drive behind random windows include it, so random windows remain
achievable. It is in the Rust solver too.

Maps: `examples/city_map.json` (the sample map, route of 8 = 98 km) and
`examples/city_large_map.json` (the large map, route of 30 = 401 km, about
97 kWh, so 2–3 charges). Random city maps: `--city` in `train.py` /
`evaluate.py` (with `--demand-range` and `--world-params` for variations).

**What realistic units change:**
- **Short routes no longer need charging.** A route of up to about 12 stops
  (100–130 km) fits on one battery, and the van leaves full. Every method,
  including the optimum, makes zero charge stops there. Charging decisions
  matter from about 15 stops.
- **Distance cost dominates.** The visit order is fixed, so most of the cost
  is distance the agent cannot change. Percentage gaps shrink and hide the
  part the agent controls (see open items).

First look, v6 zero-shot (trained on the old scale, no physics inputs), city
routes, test seeds, all proven optimal:

| Gap to optimum | 15–20 stops | 25–30 stops | 25–30 stops + windows |
|---|---|---|---|
| Optimal (exact) | $13.76 | $23.70 | $23.71 |
| **v6 zero-shot** | **2.5%** | **3.8%** | **5.0%** |
| Smart rule-based | 3.9% | 9.6% | 10.1% |
| Greedy cheapest | 9.8% | 15.6% | 19.2% |
| Charge when forced | 15.5% | 40.9% | 38.8% |

v6 transfers, but it stops to charge about twice as often as the optimum (5.7
vs 2.9 stops on 25–30-stop routes) and pays more per kWh ($0.081 vs $0.067).

### Track 3 results: v7 (AWS run 5)
Four models trained in parallel on one c8g.24xlarge spot instance (27 min of
training, 2M steps each, `city_large_map.json`, curriculum 10 → 20 → 30
stops, windows on half the routes; these used the original wide random
windows, as the one-day windows came later):

| Model | What it is |
|---|---|
| `v7_s1`, `v7_s2` | v7: station encoder + physics inputs, half the envs on random city maps |
| `v7_known_s1` | v7 on the known city map only |
| `v6city_s1` | control: the same training **without** physics inputs |
| v6 | shipped model, never trained on city maps (zero-shot) |

Test routes (gap to the exact optimum; in brackets the gap on the
controllable cost, i.e. total minus the direct-route distance cost; every
route proven optimal):

| Model | 15–20 stops | 15–20 + windows | 25–30 stops | 25–30 + windows | Random city maps, 4 / 6 / 8 / 12 stations (ctrl) |
|---|---|---|---|---|---|
| Optimal (exact) | $14.51 | $14.50 | $24.28 | $24.31 | $17.12 / 17.29 / 17.26 / 17.25 |
| **v7, seed 2** | **0.8% (13.5%)** | 1.2% (21.2%) | **0.9% (7.0%)** | **1.2% (9.8%)** | **9.9** / 12.8 / 13.2 / 10.9% |
| v7, seed 1 | 0.9% (14.9%) | **1.0% (15.8%)** | 1.1% (8.7%) | 1.3% (10.0%) | 11.9 / **11.4** / **11.2** / **9.2%** |
| v7, known map only | 1.0% (15.0%) | 1.2% (19.4%) | 1.1% (8.9%) | 1.4% (11.2%) | 20.5 / 14.0 / 16.5 / 16.1% |
| v6 retrained, no physics inputs | 0.8% (14.1%) | 1.0% (16.4%) | 1.2% (9.1%) | 1.5% (12.1%) | 12.7 / 12.2 / 11.5 / 9.9% |
| v6 zero-shot | 2.1% (35.1%) | 3.7% (62.6%) | 2.2% (18.0%) | 4.4% (34.6%) | 33.7 / 21.6 / 23.9 / 23.0% |
| Smart rule-based | 5.3% (88.2%) | 5.2% (88.0%) | 9.4% (75.6%) | 10.6% (84.0%) | 86.3 / 69.9 / 85.6 / 64.3% |
| Greedy cheapest | 13.0% (210%) | 14.1% (229%) | 17.2% (133%) | 20.3% (154%) | 103 / 75 / 70 / 69% |

Validation totals (cost, the four city sets): v7 s2 100.56, v7 s1 100.54,
v7 known 100.61, v6 retrained 100.58, v6 zero-shot 102.93. The trained
models are within 0.1% of each other on validation.

**Findings**
1. **Training at city scale is what matters.** Every city-trained model is
   within about 1% of the optimum on the total bill and 7–21% on the
   controllable cost, against 18–63% for v6 zero-shot and 76–88% for the best
   rule-based method.
2. **Physics inputs help a little, consistently.** On long routes v7 (both
   seeds) beats the same training without them: controllable gap 7.0–8.7% vs
   9.1% without windows, 9.8–10.0% vs 12.1% with windows. On short routes the
   difference is within seed noise. Charging stops on 25–30-stop routes with
   windows: optimum 2.8, v7 4.0–4.5, v6 retrained 4.7, v6 zero-shot 6.0.
3. **Mixed training maps matter for new maps.** v7 trained on the known map
   only is as good there, but clearly worse on random city maps (14–21% vs
   9–13%).
4. Short city routes leave little to optimise (the van can often finish on
   one battery), so the controllable gaps there are percentages of small
   amounts.

**Next:** retrain v7 with the one-day windows (code done; testing deferred
until the other tracks are integrated) and check whether the physics inputs
matter more when windows are tight.

## Track 4: traffic with SUMO (plan)

### Goals
1. **Real road network** instead of straight lines (reverses the earlier
   "no road graph for now" decision).
2. **Speed and energy that depend on traffic**: the same leg takes longer
   and uses a different amount of energy at 08:00 than at 14:00.
3. **An objective that weighs cost against time**: a driver's hour has a
   price, so a cheap but slow plan is not automatically best.

### Core idea: SUMO offline, lookup tables online
SUMO is far too slow to run inside the RL loop (millions of steps). So SUMO
runs **once per city scenario, offline**, and produces tables; the
environment, the exact solver and the agent only read those tables.

```
OSM extract ──netconvert──► SUMO network (.net.xml)
                              │  + traffic demand for a whole day
                              ▼
                     SUMO day simulation (edgeData, 15-min intervals)
                              │  per edge: mean speed, travel time
                              ▼
           time-dependent shortest paths between the map's nodes
           (depot, customers, stations snapped to road edges)
                              ▼
   tables per departure slot h:  road distance D[i,j], travel time T[h,i,j],
   energy factor F[h,i,j] (stop-and-go and speed along the path), path geometry
                              ▼
          map JSON + tables.npz  ──►  World  ──►  env / solver / agent
```

Optional check after planning: replay a plan in SUMO through TraCI with the
SUMO battery device, and compare predicted vs simulated time and energy
(the sim-to-model gap).

### Model changes
**One travel interface.** Every `w.dist(a, b)` and `d / w.speed` in the env
and the Rust solver goes through `World`:

| Call | Straight-line world (default) | Road world (tables) |
|---|---|---|
| `distance(a, b)` | Euclidean, as now | road distance D |
| `travel_time(a, b, t)` | distance / speed | T[slot(t), a, b], FIFO-safe interpolation |
| `leg_energy(a, b, t, leg)` | distance · rate[leg] | distance · rate[leg] · F[slot(t), a, b] |

The straight-line world keeps exactly today's floating-point operations, so
every existing model, test and result stays bit-identical (the same rule as
Track 3).

- **Speed-dependent energy becomes active.** F comes from the speed profile
  along the path: the Track 3 term (1 − a) + a (v / v_ref)² per edge, plus a
  stop-and-go factor for congested edges (calibrated against the SUMO battery
  device).
- **FIFO.** Leaving later must never mean arriving earlier, or plans could
  "wait to arrive sooner". Travel time is interpolated between slots in the
  FIFO-preserving way (Ichoua, Gendreau and Potvin, 2003).
- **The safety mask.** Energy now depends on the departure time, so `need[j]`
  uses each leg's **largest energy over the day**: still a safe guarantee,
  slightly conservative. The exact solver searches the same masked actions,
  so it stays the true optimum for the agent's action set. A time-dependent
  need table is a later refinement if the conservatism costs too much.
- **Solver bound.** Uses the **smallest** distance, time and energy over the
  day for the remaining route, which remains a valid lower bound.
- **Rust.** Receives the tables (about 60 nodes × 60 × 96 slots ≈ 350 k
  floats per scenario) and uses the same interpolation.

**Cost vs time objective.**

    objective = distance cost + charging cost + lateness + λ · route duration

- `time_cost_per_hour` λ, in $/h (a driver's wage, about $5–15/h); the
  default 0 keeps today's objective exactly.
- Route duration includes driving, charging, waiting and service, so a slow
  cheap charge is now weighed against a fast expensive one.
- **λ-conditioned policy:** train with λ drawn per episode and λ as an input,
  so one model covers the whole cost–time trade-off (a Pareto front) instead
  of one model per λ. The solver gives the exact front point for each λ.

**Observation (traffic inputs, for a v8 model).** Every time estimate in the
observation (arrival prices, window slack, price-view arrival times) uses
the travel-time tables instead of distance / speed. Extra inputs: the
current leg's congestion (time ÷ free-flow time), how that changes over the
next hours, and λ.

### Scenario data
- **City:** an OpenStreetMap extract of New Delhi, about 12 km across
  (matching the city scale of Track 3).
- **Stations:** real public charging locations from OSM where they exist,
  topped up with synthetic ones; hourly prices as now.
- **Customers:** random points snapped to road edges (per-episode visit
  orders, as now).
- **Traffic:** SUMO demand for a full day with morning and evening peaks
  (`randomTrips` or `activitygen`, scaled so peak speeds drop to a realistic
  share of free-flow); several demand seeds, so the agent does not memorise
  one day.
- **Tools:** SUMO, sumolib and TraCI install from pip (`eclipse-sumo`); the
  day simulations run on AWS (Track 7 compute), so the laptop only reads the
  tables.

### Integration (where the code changes)
| Where | Change |
|---|---|
| `traffic/` (new) | `build_network.py` (OSM → .net.xml), `simulate_day.py` (SUMO day run → edge speeds), `build_tables.py` (snap nodes, shortest paths per slot → tables.npz), `replay.py` (TraCI check of a plan) |
| `utils/world.py` | `RoadNetwork` (tables, interpolation, geometry) behind `distance`, `travel_time`, `leg_energy`; map JSON `"network": "tables.npz"`; `time_cost_per_hour` |
| `envs/evrp_env.py` | the ~30 distance/speed uses go through the interface; time cost in the reward; λ sampling; traffic inputs (`traffic_obs`) |
| `utils/optimal_solver.py`, `rust/evrp_core` | time-dependent transitions, λ term, bounds over the day |
| `evaluate.py` | cost and duration reported separately; cost–time front per method; `--lambda` |
| `utils/visualizer.py` | routes drawn along roads |
| `tests/` | straight-line world bit-identical; FIFO; mask safety under traffic; Rust = Python on road scenarios; λ = 0 equals today |

### Phases
1. **Travel interface**, straight-line default bit-identical (env + Python
   solver). **Code done.**
2. **Time-dependent travel and energy** on synthetic tables (no SUMO yet:
   a hand-made rush-hour profile), mask and bound over the day, Rust port.
   **Code done.**
3. **Cost vs time objective** (λ), λ-conditioned training option. **Code done.**

Phases 1–3 are tested (`tests/test_tracks.py`, batched with Tracks 3 and
5): leaving later never arrives earlier, rush hour is slower than night,
masked play never runs flat under traffic and λ, the exact solver equals
brute force under traffic and λ (Python and Rust), Rust = Python with the
same node count from the start and mid-route, return = 50 − objective with
λ, and the 724-value regression snapshot is still bit-identical with traffic
off and λ = 0.

**Bug found by the tests and fixed:** the synthetic road network gave each
pair its own detour factor, so going via a station could be shorter than the
direct road, and the solver's bound (which assumes detours never help) pruned
the true optimum. Road distances are now shortest-path closures, and the
bounds use shortest-path closures of the fastest times and least energies
over the day (`RoadNetwork.tmin`, `emin_dist`), which hold for any path even
when travel times change through the day.

4. **SUMO pipeline (phase 4): code done.**
   - `traffic/build_network.py`: New Delhi OSM extract (default bounding box
     77.15–77.27 E, 28.57–28.68 N, about 12 × 12 km) → `netconvert` → road
     network, plus public charging stations from OSM.
   - `traffic/simulate_day.py`: per day, random trips over 24 h following a
     demand profile with morning and evening peaks (timing and size vary by
     day), a SUMO run writing per-edge speeds every 15 minutes; days in
     parallel.
   - `traffic/build_tables.py`: snaps depot, customers and stations to the
     road graph, runs fastest-path searches per day and slot (networkx), and
     writes the RoadNetwork `.npz` plus a city map JSON pointing at it.
     Tested on a small hand-made SUMO network and two days of edge data.
   - Scaled up for New Delhi (2 Dec 2026): `build_tables.py --jobs N` computes
     the 6 days × 96 slots of path searches in N processes (identical tables,
     tested; one process would take hours on the Delhi graph), and with
     `--stations-file` keeps at most `--stations` real OSM charging stations,
     chosen well spread (farthest-point sampling), tops up with random
     junctions when OSM has fewer, and makes station names unique.
   - Running on AWS (run `run6sumo`, `cloud/cloud_sumo.sh`, c7i.16xlarge):
     Overpass download of roads + charging stations in the 12 × 12 km box,
     netconvert, 6 simulated days, tables for 40 customers + 8 stations, and a
     sanity check (rush hour vs night travel times, masked play finishes).
     `replay.py` (TraCI check of a plan) is still to write.

### First traffic result (local, 2 Dec 2026, before v8)
v7 (run 5, `v7_s2`, never trained on traffic) on `city_large_map.json`, 12 test
routes of 20–25 stops, `--city --traffic synthetic --time-cost 0`, exact optimum
from the Rust solver (all 12 proven):

| Method | Avg cost | Gap | CtrlGap |
|---|---|---|---|
| Optimal (exact) | $24.24 | 0.0% | 0.0% |
| v7 (zero-shot) | $25.17 | 3.9% | 26.0% |
| Smart rule-based | $27.75 | 14.7% | 98.3% |
| Greedy cheapest | $31.44 | 30.3% | 201.9% |
| Charge when forced | $35.47 | 46.1% | 315.1% |

No battery failures for any method. Source: `outputs/quick/traffic_v7_l0.txt`
(`outputs/` is not tracked). v8 (trained on traffic, λ input) is training in run 6.

### What phases 1–3 added (for testing later)
| Piece | Where | What to test |
|---|---|---|
| `RoadNetwork`: tables (days × 96 slots × n × n), interpolation between slot midpoints, FIFO repair, best/worst over the day, `.npz` save/load | `utils/traffic.py` | leaving later never arrives earlier; interpolation continuity at midnight; save/load round trip |
| `synthetic_network(world, days, seed)`: road distance = straight line × 1.15–1.45; free flow 1.25 × average speed; morning (≈09:00) and evening (≈18:30) rush whose depth and timing vary by day; per-road sensitivity; energy factor (1 − a) + a(v/v_ref)² + 0.3 × congestion | `utils/traffic.py` | rush-hour legs slower; deterministic per seed |
| `World.travel_time`, `min_travel_time`, `energy_factor(_max/_min)`, `with_network`, `without_network`, `with_day`; map JSON `"network": "file.npz"` | `utils/world.py` | straight-line world unchanged; JSON round trip |
| Env: `traffic="map"/"synthetic"/"off"`, `traffic_days`, a day drawn per episode; `_simulate_traffic` (each part of a leg timed at its own departure); need table, charge targets and clamp on the day's worst energy; deadlines on the fastest time; observation timing along the route with real travel times | `envs/evrp_env.py` | masked random play never dies under traffic; observation in [0, 1] |
| Cost of time: `time_cost_per_hour` λ or `lambda_range` (drawn per episode) with `lambda_obs` (one input, λ squashed x/(x+10)); `Leg.time_cost = λ × hours from leaving to being ready to leave the next stop`; summary reports `time_cost`, `route_hours` | `envs/evrp_env.py` | λ = 0 identical; return = 50 − objective still holds |
| Solver bounds: least energy and fastest time over the day; λ term in the bound | `utils/optimal_solver.py`, `rust/evrp_core` | solver = brute force under traffic and λ; Rust = Python (same node count) |
| Flags: `--traffic`, `--traffic-days`, `--time-cost`, `--lambda-range` (train); `--traffic`, `--time-cost` (evaluate) | `train.py`, `evaluate.py` | configs saved and reloaded |
4. **SUMO pipeline** for one city: network, day simulation, tables, replay check.
5. **v8:** traffic inputs, training on AWS, evaluation against the exact
   optimum and the cost–time front.
6. **Docs and results.**

Code first, testing batched once the other tracks are integrated (decided
2 Dec 2026); phases 1–3 need no SUMO and can start straight away.

### Decisions (2 Dec 2026)
- **City:** New Delhi (OpenStreetMap extract, about the Track 3 city size).
- **Days:** several simulated traffic days; each episode draws one.
- **λ:** taken as a model input (λ-conditioned policy).
- **Departure slots:** 15 minutes (96 per day).

## Track 5: density benchmarks

### What density means here
The visit order is fixed, so adding customers to a map that a route never
visits changes nothing. Two densities that do matter:
- **stop density** = route stops per km²: same number of stops on a smaller
  or larger city (dense = short legs; sparse = long legs, more charging);
- **station density** = stations per km² on that map.

### How it is integrated
`benchmarks/density.py` sweeps map size × station count on random maps with
routes of `--visit` stops. It reuses `evaluate.py`'s settings, so `--city`,
`--traffic`, `--time-cost`, `--tw-prob` and `--model` all apply.

Since 2 Dec 2026 (second version):
- **Work unit = one (cell, route) pair.** `--jobs N` (0 = one per core) runs
  them in a spawn process pool with one torch thread per worker; results are
  merged per cell in seed order, so they are identical to `--jobs 1` (tested).
- **Own seeds:** `DENSITY_SEED_START = 5,000,000` (`envs/evrp_env.py`), seed =
  start + (round(10·half)·100 + stations)·1000 + route; episodes < 1000.
  Run 6 and the first look below used the older test-seed formula.
- **Per cell:** difficulty (mean route energy ÷ battery, driving direct; the
  optimum's mean number of charges; routes proven / run), gap to the optimum
  (± SE) and controllable-cost gap per method, **battery deaths counted per
  method** (a death no longer crashes the cell), and the **paired difference
  to the agent**: per route (method − agent) ÷ optimum, mean with a 95% t
  interval and the share of routes where the agent is cheaper.
- **Unproven or infeasible optimum:** the route is skipped and counted
  (`evaluate.make_optimal_policy` no longer indexes an empty plan;
  `run_episode` reports `proven` only for a feasible plan).
- **Stations** are placed by `generate_world` in a ring around the depot
  (0.25–0.75 of the half-size, evenly spaced in angle with jitter), not
  uniformly; station density is therefore "stations per map area" with that
  layout.
- **Outputs:** JSON `{"settings", "cells"}` (model, train_config hash,
  windows, traffic, λ, solver, seed formula); markdown with the settings line
  and tables for difficulty, gap, controllable gap and paired differences;
  heatmaps of the controllable gap.
- Tests: paired CI and seed uniqueness, deaths counted, `--jobs 1` = `--jobs 2`,
  smoke test.

```bash
python benchmarks/density.py --city --half-sizes 8,12,18 --stations 3,6,12 \
    --visit 15 --episodes 30 --jobs 0 --tw-prob 0 --out outputs/density_city
```

### First results (v6 zero-shot, city units, no windows, 12 routes per cell)
Gap to the optimum (± standard error):

| Map width (stops/km²) | 3 stations | 6 stations | 12 stations |
|---|---|---|---|
| 16 km (0.059) | v6 0.0% · smart 0.0% | 0.0% · 0.0% | 0.0% · 0.0% |
| 24 km (0.026) | v6 3.0 ± 1.2% · smart 3.2% | 1.0 ± 0.5% · 2.8% | 1.3 ± 0.4% · 4.2% |
| 36 km (0.012) | v6 5.0 ± 1.7% · smart 12.5% | 3.5 ± 1.1% · 12.3% | 1.6 ± 0.4% · 7.9% |

- **Dense stops: nothing to optimise.** A 15-stop route in a 16 km city fits
  on one battery, so every method, the optimum included, never charges.
- **Sparser stops: charging matters, and the agent's lead grows.** On the
  36 km map v6 is 2.5–7× closer to the optimum than smart rule-based.
- **More stations help the agent most** (5.0% → 1.6% on the sparse map);
  the rule-based method gains less.
- 12 routes per cell is a first look; the full run (30+ routes, v7, traffic
  and windows) goes to AWS.

### Review of the integration (2 Dec 2026)
What is integrated and stays: `benchmarks/density.py`, its smoke test, the
first results above, the run-6 density jobs (`cloud_jobs.sh`), the deck slides.

Bugs found (1–5 fixed on 2 Dec 2026, second version above; step 7 of the plan below still open):
1. **A dead episode crashes its cell.** `run_cell` reads `info["objective"]`
   for every method; a battery death returns `{"dead": True}` with no
   objective, so one death loses the whole cell (KeyError). `evaluate.py`
   already counts deaths; density should too.
2. **An infeasible optimum crashes.** If the solver returns no plan,
   `make_optimal_policy` indexes an empty action list (IndexError).
3. **Thread oversubscription.** Cell processes keep torch's default thread
   count, so 9 cells × all cores compete. `evaluate.py` sets one thread per
   worker; `density.py` does not.
4. **Silent selection bias.** Routes the solver cannot prove optimal are
   dropped; the markdown table does not show how many, and the hardest cells
   (sparse maps, λ > 0) lose the most.
5. **Outputs lack their settings.** The JSON and markdown do not record the
   model, windows, traffic or λ, so different runs' files cannot be told apart.

Improvements:
- **A difficulty axis that explains the zeros:** per cell, mean route energy ÷
  battery capacity and the optimum's number of charges. Dense cells score 0%
  because no route needs charging.
- **Paired statistics:** all methods run on the same routes, so report the
  paired difference to the agent with a confidence interval.
- **Finer parallelism:** distribute (cell, route) pairs instead of whole cells
  (today 9 processes on a 192-core instance).
- **Own seed range** (`DENSITY_SEED_START`) and a note that stations sit in a
  ring around the depot (0.25–0.75 of the half-size), not uniformly.
- **Tests:** death handling; identical results with and without `--jobs`.

### Bug-fix implementation plan
Order: correctness first (results can be lost), then reporting, then speed.
Every fix keeps defaults bit-identical (the 724-value snapshot) and gets a test
in `tests/test_tracks.py`; the whole batch is tested once at the end.

| Step | Fix | Where | Test |
|---|---|---|---|
| 1 | Count deaths per method (as `evaluate.benchmark` does); a dead episode adds to `deaths[m]`, not to the gap | `density.run_cell` | monkeypatched policy that dies → cell completes, deaths = 1 |
| 2 | Infeasible or unproven optimum: skip the route and count it (`skipped`), never index an empty plan | `evaluate.make_optimal_policy`, `density.run_cell` | solver stub returning no actions |
| 3 | `torch.set_num_threads(1)` and `OMP_NUM_THREADS=1` in each cell worker | `density.py` (pool initializer) | — (speed only) |
| 4 | Write `proven / episodes`, deaths and the full settings (model path, train_config hash, windows, traffic, λ, seeds) to JSON and to the markdown header | `density.write_outputs` | smoke test checks the header |
| 5 | Pool over (cell, route) tasks, results merged per cell in seed order | `density.main` | serial vs `--jobs 2` give identical JSON |
| 6 | Difficulty columns (energy ratio, optimum's charges) and paired CIs | `density.run_cell`, `write_outputs` | values present and finite |
| 7 | `RoadNetwork.with_day` without recomputation (see speed plan, step 1) | `utils/traffic.py` | tables equal to a fresh build; day switch < 1 ms |

## AWS run 6 results (2 Dec 2026; logs in `models/experiments/cloud_run6_logs/`)
Training of all five models finished (05:25 → 06:18 IST). Evaluation of the
traffic sets with λ > 0 and the v8 density run could not finish before the
5-hour failsafe (exact solves up to 300 s per route with the old λ bound), so
the instance shut down before uploading the **models**; the logs below were
uploaded. Retraining needs ~1 h on AWS; with the tighter λ bound (speed plan)
the λ > 0 evaluation becomes feasible.

**v7w = v7 retrained with one-day delivery windows** (city routes, gap to the
optimum, controllable-cost gap in brackets; v7 = run 5 model, same sets):

| Set | v7w seed 1 | v7w seed 2 | v7 (run 5) | Smart rule-based |
|---|---|---|---|---|
| 15–20 stops | 0.9% (13.9%) | 0.9% (14.6%) | 0.8% (13.5%) | 5.3% (88.2%) |
| 15–20 + windows | 1.0% (15.5%) | 1.0% (16.1%) | 1.5% (23.9%) | 6.2% (103.5%) |
| 25–30 stops | 1.0% (7.9%) | 0.9% (7.1%) | 0.9% (7.0%) | 9.4% (75.6%) |
| 25–30 + windows | **1.2% (9.5%)** | 1.5% (11.9%) | 2.2% (16.5%) | 21.0% (155.7%) |

Training with one-day windows helps exactly where windows apply (25–30 stops
with windows: controllable gap 16.5% → 9.5–11.9%) and costs nothing without.

**Synthetic traffic, λ = 0** (20–25 stops, 50 routes, all proven): v7w (no
traffic training) 3.2% (20.5%); v8 seeds 5.8% / 6.2%; fixed-λ=10 control
11.0%; smart rule-based 15.1% (99.6%). At λ = 0 the λ-conditioned v8 does not
beat v7w. **Random maps with traffic, λ = 10, 12 stations** (only 7/50 routes
proven): v8_lam10 2.8%, v8 3.9%, v7w 4.5%, smart 6.4%; too few routes to conclude.

**Density (v7w, 30 routes of 15 stops per cell, no windows)**, gap to the
optimum, agent / smart rule-based:

| Map width | 3 stations | 6 | 12 |
|---|---|---|---|
| 16 km | 0.0 / 0.0% | 0.0 / 0.0% | 0.0 / 0.0% |
| 24 km | 0.8 / 3.2% | 0.3 / 3.6% | 0.4 / 3.7% |
| 36 km | 2.0 / 10.3% | 1.7 / 10.2% | 1.1 / 8.7% |

(With windows: `density_v7w_tw.md`.) Same picture as the first look, with
tighter errors: dense maps need no charging; the agent's lead grows as stops
spread out (5–9× closer to the optimum than the rule on 36 km maps).

## Speed plan (Track 1, phase 2)
Measured 2 Dec 2026 (cProfile, 1,500 masked random steps, random city maps,
synthetic traffic, λ input): **2.23 ms per environment step**, against 0.20 ms
without traffic. Under traffic the environment is now the bottleneck (v8
trains at ~720 steps/s per run against ~1,100 for v7). Where the time goes:
- **38%: recomputation every episode.** `RoadNetwork.with_day` uses
  `dataclasses.replace`, which re-runs `__post_init__`: the FIFO repair and
  three Floyd–Warshall closures, once more on top of building the synthetic
  network.
- **~30%: Python interpolation.** About 448k `_interp` calls per 1,500 steps,
  through `_simulate_traffic` from `valid_legs`. The mask simulates all 61
  actions each step, although the trip to a station is the same for its 5
  charge levels.

Plan, best gain for the effort first:

| # | Change | Tech | Expected gain |
|---|---|---|---|
| 1 | `with_day` copies without recomputing; mask computes each station trip once and reuses it for every level | Python | ~2× under traffic |
| 2 | Mask, step and observation in Rust: `evrp_core` already has line-for-line `simulate` / `valid_legs`; expose them through PyO3 and keep Python as the reference (equivalence tests, like the solver) | Rust | 20–50× env compute |
| 3 | Solver: agent's plan as the first incumbent; λ bound includes the least charging time for the missing energy; (battery, time) dominance instead of an exact memo key; parallel search (rayon) | Rust | many times fewer nodes; more λ > 0 routes proven |
| 4 | Batched environment in one Rust call (EnvPool style) instead of SubprocVecEnv: pipe traffic is 1.24 of the 1.8 ms per rollout step | Rust | training ~10–20× (20–50k steps/s per machine) |
| 5 | Inference: policy to ONNX, observation built in Rust | Rust / C++ (onnxruntime) | 14 ms → ~1 ms per route |
| 6 | Table building: Dijkstra in Rust (petgraph) or C++ instead of networkx | Rust / C++ | minutes → seconds |
| 7 | Long term: environment and PPO in JAX, thousands of envs on a GPU | JAX | 1M+ steps/s; large rewrite |

Steps 1 and 7 of the bug-fix plan overlap; steps 2–4 reuse the existing Rust
crate.

### Done (2 Dec 2026)
Measured with `benchmarks/speed_check.py` (random city maps, validation seeds;
`outputs/speed/before.json`, `after2.json`), 8-core Apple laptop:

| | Before | After |
|---|---|---|
| Env step, synthetic traffic + λ input | 1.20 ms (830/s) | **0.61 ms (1,650/s)** |
| Env step, no traffic | 0.34 ms (2,950/s) | **0.17 ms (5,800/s)** |
| Action mask, traffic | 0.29 ms | **0.004 ms** (70×) |
| Action mask, no traffic | 0.14 ms | **0.003 ms** |
| Solver, λ = 10, 6 routes of 14–16 stops | 388k nodes, 0.71 s | **207k nodes, 0.41 s** |
| Solver, λ = 0 | 8,534 nodes | 8,534 nodes (unchanged) |

What changed (every default result is unchanged: masks, observations,
random windows and rewards were compared step by step against the committed
code under traffic, λ and windows, and against the Python reference in tests):
1. `RoadNetwork.with_day` is a shallow copy (no FIFO repair or Floyd–Warshall
   per episode).
2. **Rust action mask:** `evrp_core.MaskEngine`, built at each reset from the
   solver's problem dict (large arrays passed as raw float64 bytes) and asked
   once per step; `EVRPEnv(mask_backend="auto"|"rust"|"python")`, auto uses
   Rust when built. Its `fastest()` also gives the reference plan behind
   random time windows.
3. Observation: the per-(leg, station) worst-case energy table is computed
   once per episode; arrival estimates use `RoadNetwork.travel_times`
   (vectorised over stations, same operation order as the scalar version).
4. **Solver:** with λ > 0 the bound adds λ × (missing energy ÷ full charging
   power), a valid lower bound on charging time (Python and Rust identical,
   so node counts still match); optional `incumbent=(cost, actions)` starts the
   search from a known plan (`plan_cost` evaluates one).
5. Tests: Rust mask = Python mask (with and without traffic), vector travel
   times = scalar, `with_day` shares tables, incumbent keeps the optimum and
   needs no more nodes.

Next on this plan: the synthetic network built per episode on random maps is
now about half of a traffic step (~9 ms per reset: FIFO repair and shortest
paths), then step 4 above (batched Rust environment, removing the pipe
traffic of SubprocVecEnv), then ONNX inference.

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

## AWS run 8 results (2 Dec 2026; logs in `models/experiments/cloud_run8_logs/`)
Rerun of run 6 with the run-7 fixes (cleanup never stops half-way, failed tests
reported but not fatal). All five models trained (42 min) and every evaluation
finished (16 min). **v7w reproduced run 6 exactly** (same seeds, same numbers:
training is deterministic), so the run-6 v7w table above stands.

**Traffic with a price on time** (20–25 stops, 30 routes per λ; only 8–12 of
30 routes proven optimal, so these gaps are against the best plan found):

| λ ($/h) | v8 s1 | v8 s2 | v8 fixed λ=10 | v7w (no traffic training) | Smart rule-based |
|---|---|---|---|---|---|
| 0 (50 routes, all proven) | 5.8% | 6.2% | 11.0% | **3.2%** | 15.1% |
| 5 | 4.1% | 5.7% | **3.4%** | 8.5% | 18.0% |
| 10 | 4.1% | **3.4%** | 3.2% | 9.7% | 18.6% |
| 20 | 4.4% | 4.3% | **3.6%** | 11.4% | 20.4% |
| 10 + windows | **7.4%** | 9.5% | 7.8% | 17.1% | 39.4% |

Once time has a price, traffic training matters: v8 is 2–3× closer to the
optimum than v7w and 4–5× closer than the rule. One λ-conditioned model is as
good as a model trained for one fixed λ (within seed noise), except at λ = 0.

**Density with traffic and λ = 10 (v8 s1, 15 stops):** agent 2.0–6.1% vs smart
rule 1.1–17.0%; on dense maps (16 km) all methods are within ~2–3%, on sparse
maps (36 km) the agent stays at 5–6% while the rule reaches 14–17%.

**New Delhi (run8sumo):** 6 SUMO days simulated on the OSM network (70 min on
c7i.16xlarge), tables built (49 nodes: depot, 40 customers, 8 real charging
stations), `examples/delhi_map.json` + `.npz`; sanity check: masked episodes
finish without running flat. Next: v8 trained on these tables.

## Plan A: batched Rust training env (2 Dec 2026; docs/PLAN_A_RUST_ENV.md)
`train.py --vec rust` steps all training envs in one call of
`evrp_core.BatchEnv` (rust/evrp_core/src/env.rs; wrapper envs/rust_vec_env.py).
Episodes are still generated by `EVRPEnv.reset` (same seeds), exported with
`EVRPEnv.export_episode()`. Synthetic traffic tables are built in Rust for every
env type (`evrp_core.synthetic_tables`, one thread per day) from Python's random
draws; the route and battery tables are computed as arrays.

Checks (tests/test_tracks.py, 12 new tests, 114 in total):
- observations, masks, rewards, dones, terminal observations and summaries are
  **bit-identical** to the Python env on 8 setups (abstract, random maps, map
  windows, city, city random, traffic + λ input, traffic + fixed λ, road network
  from a file): 0 of 2.2 million observation values differ
- synthetic traffic tables bit-identical to numpy; route/battery tables
  bit-identical to the loop version on 400 episodes
- two PPO updates give the same network with either env
- one detail that mattered: Python's `sum()` of floats is compensated
  (Neumaier, CPython ≥ 3.12), so the Rust side uses the same algorithm

Speed (8-core laptop, 8 envs, per 32,768 steps; the laptop varies ~10%):

| | rollout `--subproc` | rollout `--vec rust` | total saved |
|---|---|---|---|
| City, no traffic (v7w) | 5.9 s | 3.5 s | 15–17% |
| Synthetic traffic + λ (v8) | 10.0 s | 5.8 s | 19–21% |

The PPO update (~9–10 s per 32,768 steps) is untouched; it is now ~65–75% of
training time, so the next lever is the update (GPU), not the environment.
Acceptance on AWS. Run 9 (v7w seed 1 with `--vec rust`) trained in 19 min but
did **not** reproduce run 8 exactly: 0.9 / 1.7 / 1.0 / 1.8% on the four city
sets vs 0.9 / 1.0 / 1.0 / 1.2% (the no-window sets agree, the window sets moved
by up to 0.7 points, i.e. like another seed). Cause: SB3's `DummyVecEnv` (which
RustVecEnv copied) stores rewards as float32, `SubprocVecEnv` (every cloud run
uses `--subproc`) as float64; reward normalisation then differs in the 7th
digit and PPO follows a different path. The Rust env itself was exact. Fix:
RustVecEnv returns float64 rewards; the tests now compare against
`SubprocVecEnv` and a short training gives bit-identical weights
(`torch.equal`). **Run 10 (with the fix) passed:** the full 2M-step v7w seed 1
trained with `--vec rust` has the same weights as run 8's (policy checksum
5727339d…), and identical validation and test results on every set. Logs:
`models/experiments/cloud_run10_logs/`.
