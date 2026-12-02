# BTP Project Log — EV routing with time-of-use charging prices

Living record of the whole project, kept for writing the **report** (IIT Patna
BTP thesis template) and the **presentations** (SimpleDarkBlue Beamer
template). Every number here comes from a script or log in this repository;
where it comes from is noted. Update this file whenever a phase ends.

- Student: Chaitanya Saagar (2301CS77); supervisor: Prof. Arijit Mondal, CSE, IIT Patna
- Code: `RL-Engine/` (main engine), `Manual-Simulation/` (phase 1),
  `presentation/` (slides), `docs/` (this file)
- Detailed technical reference: `RL-Engine/PLAN.md` (MDP, every table)

---

## 1. Problem

An electric delivery van starts at a depot, visits a **user-given list of
customers in a fixed order**, and returns to the depot. Charging stations have
**hourly (time-of-use) prices**. On every leg the vehicle decides whether to
drive straight to the next customer or **detour to a station**, and **how much
to charge** there. Goal: minimise distance cost + charging cost (+ lateness
penalties when customers have delivery time windows), never running out of
battery.

Why it is hard: with N customers, M stations and L charge levels there are
(1 + M·L)^(N+1) plans. For N = 20, M = 6, L = 5 that is 31^21 ≈ 2·10^31.
Decisions interact through the battery and the clock (charging now changes
what you pay later and when you arrive).

## 2. Phases (chronological)

| Phase | What | Where | Key result |
|---|---|---|---|
| 1a. Brute force | Toy world (5 customers, 4 stations, full charges only, free order): enumerate all 557,400 paths | `Manual-Simulation/evrp_toy_bruteforce.py` | Optimum $17.10; greedy "charge when low" $42.69 (+150%) |
| 1b. Smart rule-based solver | Multi-seed nearest-neighbour construction, best station insertion (detour + charge cost), opportunistic charging when price < 0.65 × average, 2-opt | `Manual-Simulation/evrp_scaled_simulation.py` | Toy: $18.48 (+8.1% over optimum); 15 customers / 8 stations (~10^17 paths): $54.12 vs greedy $80.68 (−33%) |
| 2. Reformulation | Professor's requirements: visit order **fixed and given**, graph fully known, agent decides only charging (where + how much), return to depot | `RL-Engine/` | Problem becomes a sequential decision per leg |
| 3. Baseline RL (v1) | MaskablePPO, full charge only | `models/archive/v1_full_charge` | $42.37 vs optimum $30.65 on its benchmark |
| 4. v2–v5 | Partial charging, time windows, whole-route view, clamp, warm start | `RL-Engine/` | v5: 16.0% / 25.0% above optimum (short / long routes) |
| 5. Track 1 (performance) | Profiling, parallel evaluation, **Rust exact solver** (~100× faster) | `benchmarks/`, `rust/evrp_core` | 30-customer routes solved to proven optimality in ~4 s |
| 6. Track 2 (v6) | Shared station encoder: one model for any number of stations | `policies/station_encoder.py` | 10.2% / 21.4%; works on unseen 4–12-station maps |
| 7. Track 3 (physics, v7) | Load/speed-dependent energy, tapered charging, service time, realistic city units, physics inputs | `utils/world.py`, `envs/evrp_env.py` | v7 on 25–30-stop city routes: 0.9% above optimum, 7.0% on the controllable cost (v6 zero-shot 18.0%, smart rule-based 75.6%) |

## 3. Model versions (what changed each time)

| Version | Change | Inputs | Test gap short / long (no windows) |
|---|---|---|---|
| v1 | Full charge only | — | (old benchmark) |
| v2 | Partial charging (just enough / 25 / 50 / 75 / 100%), next two legs only, action mask, time windows, curriculum 5→15→30 | 65 | 27.2% (pre-clamp), 21.3% after clamp |
| v3 | + whole route, each station summarised by its **smallest detour** | 113 | no gain at 2M steps |
| v4 | Whole route summarised by **cheapest reachable price** | 117 | cheaper per kWh but overbuys energy; 37.9% short (with clamp) |
| clamp | Env rule: never charge beyond the energy needed to finish | — | lowers every method's cost (optimum −2%) |
| v5 | v4 + clamp, **warm-started** from v2 + clamp weights | 117 | **16.0% / 25.0%** |
| v6 | Same information, **one row per station through a shared network** (DeepSets, mean+max pooling), 12 padded slots, 4M steps | 219 | **10.2% / 21.4%**; unseen 4/6/8/12-station maps 19.0/17.8/15.7/10.9% |
| v7 | v6 + 7 global and 1 per-station **physics inputs**; trained in realistic city units (curriculum 10→20→30 stops) | 219 + 7 + 12 | city 25–30 stops: 0.9% / controllable 7.0% (seed 2); same training without physics inputs 1.2% / 9.1% |

Controls that support the claims:
- Run 4: v5 recipe at 4M steps barely changes (14.7% / 25.6%); v6 recipe at
  2M already beats it (12.6% / 20.9%) → the gain is the architecture.
- Two v6 seeds within 2 points of each other on every set.
- Curriculum vs none (v2): small but consistent edge for the curriculum.

## 4. Main results (held-out test routes, gap = mean extra cost over the exact optimum)

Original maps (abstract units):

| Method | Short | Short + windows | Long | Long + windows |
|---|---|---|---|---|
| Optimal (exact, Rust B&B) | $22.42 | $25.53 | $82.10 | $91.30 |
| **v6** | **10.2%** | **20.8%** | **21.4%** | **28.7%** |
| v5 | 16.0% | 25.3% | 25.0% | 30.9% |
| Smart rule-based | 35.4% | 47.0% | 51.2% | 48.1% |
| Greedy cheapest | 48.1% | 50.4% | 73.3% | 67.3% |
| Charge when forced | 84.3% | 67.9% | — | — |

Unseen maps (random 40-customer maps, routes of 15): v6 19.0 / 17.8 / 15.7 /
10.9% for 4 / 6 / 8 / 12 stations; smart rule-based 50.2 / 47.8 / 41.3 / 35.1%;
v5 runs only on 6 stations (29.2%).

City scale (km, h, $; v6 zero-shot): 25–30 stops 3.8% gap (smart 9.6%),
with windows 5.0% (smart 10.1%); on the **controllable cost** (total minus the
fixed direct-route distance cost) v6 28.7% vs smart 90.1% (6 routes).

City scale, trained (run 5, gap to optimum, controllable gap in brackets):
v7 0.9% (7.0%) on 25–30 stops, 1.2% (9.8%) with windows; v6 retrained without
physics inputs 1.2% (9.1%) / 1.5% (12.1%); v6 zero-shot 2.2% (18.0%) / 4.4%
(34.6%); smart rule-based 9.4% (75.6%) / 10.6% (84.0%). Finding: training at
city scale gives most of the gain; physics inputs add a small, consistent edge
on long routes.

Traffic (Track 4, first local test, 12 routes of 20–25 city stops on synthetic
rush-hour traffic, λ = 0): v7 without traffic training 3.9% above the optimum
(controllable 26.0%); smart rule-based 14.7% (98.3%); no battery failures.

Sources: `RL-Engine/models/experiments/cloud_run{2,3,4,5}_logs/*summary.txt`,
`RL-Engine/PLAN.md`.

## 5. Methods in one paragraph each (for the report's methodology chapter)

- **MDP.** One decision per leg; action = go direct or (station, charge level);
  reward = −(distance cost + charging cost + lateness penalty), +50 on
  completion, so the return is exactly 50 − objective.
- **Action mask.** A table `need[j]` (least battery on arriving at stop j to
  still finish), computed backwards from the depot, keeps only actions that
  leave the route finishable; random play under the mask never runs flat
  (tested). With windows, on-time actions are preferred when they exist.
- **Clamp.** Charge targets capped at the energy to finish the route from that
  station.
- **Exact solver.** Depth-first branch and bound over the env's own transition
  model; bound = cost so far + direct distance cost of the rest + missing
  energy × cheapest price; memo on (leg, battery, time). Rust port is
  step-for-step identical (same node counts).
- **Station encoder.** Global MLP + shared station MLP → mean+max pooling →
  context; each station's charge-level scores come from a shared head on
  [context, station embedding]; permutation-equivariant (tested).
- **Physics (Track 3).** rate[j] = base · (1 + load_factor · load/payload) ·
  ((1 − a) + a (v/v_ref)²); charging power flat to 80% SoC then linear taper;
  time = closed-form integral; service time per stop. Defaults reproduce the
  old model bit for bit (724-value regression snapshot).
- **Training.** MaskablePPO (sb3-contrib), lr 3e-4, n_steps 2048, 8 parallel
  envs, curriculum of route lengths, windows on half the routes; seeds split
  into train / eval-callback / validation / test ranges.
- **Compute.** Many runs in parallel on AWS EC2 spot (Graviton c8g), each
  instance self-terminating; e.g. 8 trainings in 16 min for ~$0.60.

## 6. Data

All data is synthetic and generated by the code (no external dataset):
- `examples/sample_map.json`: 15 customers, 6 stations, 24-hour price
  schedules ($0.06–0.40/kWh), a visit order of 8.
- `examples/large_map.json`: 40 customers, same stations (curriculum).
- `examples/sample_map_tw.json`: with delivery windows.
- `examples/city_map.json`, `city_large_map.json`: the same layouts in km
  (±12 km city), parcel demands, the CITY_PARAMS van (40 kWh, 0.22 kWh/km,
  +25% at 800 kg, 50 kW charging tapering above 80%, 35 km/h, 6 min/stop).
- Random maps: `utils/world.generate_world` (seeded; any number of customers
  and stations).
- Seed ranges: train 0–999,999; eval callback 2,000,000+; test 3,000,000+;
  validation 4,000,000+.

## 7. Decisions log

| Date | Decision |
|---|---|
| Oct 2026 | Customer order fixed by the user; agent only decides charging |
| Nov 2026 | Euclidean complete graph (road network deferred to Track 4) |
| 1 Dec 2026 | Long jobs run on AWS spot, not the laptop |
| 1 Dec 2026 | v6 (enc_ds_known_s1) replaces v5 as the shipped model |
| 2 Dec 2026 | Track 3 uses realistic city units (km, h, $) |
| 2 Dec 2026 | The van always leaves the depot fully charged |
| 2 Dec 2026 | City time windows = one-day delivery slots (deadline 0.25–1.5 h after a feasible arrival, 1–4 h wide); code done |
| 2 Dec 2026 | Testing of new code is batched: run after the other tracks are integrated |
| 2 Dec 2026 | Track 4 plan: SUMO runs offline and produces time-dependent travel-time/energy tables; env, solver and agent read the tables (plan in RL-Engine/PLAN.md) |
| 2 Dec 2026 | Track 4 decisions: New Delhi, several simulated days, λ as a model input, 15-minute departure slots |
| 2 Dec 2026 | Track 4 phases 1–3 coded (travel interface, synthetic time-dependent traffic, cost-vs-time objective); untested except the bit-identical regression snapshot |
| 2 Dec 2026 | Track 4 phase 4 coded (SUMO pipeline for New Delhi: OSM network, traffic days, tables); tested on a hand-made network, New Delhi runs pending on AWS |
| 2 Dec 2026 | Track 5: density = stops per km² (map size) and stations per km²; benchmarks/density.py; first results: dense cities need no charging, the agent's lead grows as stops get sparser |
| 2 Dec 2026 | Batched testing of Tracks 3–5: 22 new tests; found and fixed an invalid solver bound on non-metric road tables |
| 2 Dec 2026 | Run 6: v7w (one-day windows) best on city routes with windows (25–30 + windows 1.2% / ctrl 9.5% vs v7 2.2% / 16.5%); density v7w 0–2% vs smart 0–10%; at λ = 0 traffic v7w 3.2% beats v8 5.8–6.2%; λ > 0 sets unfinished; models not uploaded (failsafe) |
| 2 Dec 2026 | Speed work: Rust action mask (`MaskEngine`), day switch without recomputation, cached/vectorised traffic observation, tighter λ bound and solver incumbent; env step 2× faster (traffic 1.20 → 0.61 ms), mask 70× faster, λ = 10 solver nodes −47%; results bit-identical |
| 2 Dec 2026 | Track 5 density benchmark v2: (cell, route) parallelism, own seed range (5,000,000+), deaths counted, difficulty columns (energy ÷ battery, optimum's charges), paired differences with 95% CIs, settings stored with results; 3 new tests |
| 2 Dec 2026 | New Delhi OSM now cut from Geofabrik's Northern India extract (pyosmium): Overpass servers returned 504 even for 4 km tiles |
| 2 Dec 2026 | AWS run 6 launched: v7w (v7 + one-day windows, 2 seeds), v8 (synthetic traffic + λ input, 2 seeds), fixed-λ control, full density run; New Delhi SUMO pipeline on a separate x86 instance (`run6sumo`). `build_tables.py` parallelised and capped at 8 well-spread OSM stations for it |

## 8. Limitations (honest list)
- Traffic so far synthetic; New Delhi SUMO tables and traffic-trained v8 pending (run 6).
- Synthetic maps and prices; no real tariff or fleet data yet.
- One vehicle, fixed visit order (routing itself is not optimised).
- Still a 20–29% gap to the optimum on long routes with windows (abstract units).
- Speed-dependent energy is inert until legs have different speeds.

## 9. Future work
Track 4 (SUMO traffic, road network, cost-vs-time objective), Track 5
(density benchmarks), Track 6 (interactive visualisation, ONNX export),
Track 7 (AWS deployment: Lambda API, S3/CloudFront front end, budget alerts).

## 10. Figures available
- `Manual-Simulation/world_map.png`, `world_map_scaled.png`, `price_heatmap.png`
- `RL-Engine/outputs/*.png` (route of each method, price heatmap, learning curve)
- `presentation/endterm/figures/` (charts made for the end-term slides)

## 11. References (used in the slides)
1. M. Schneider, A. Stenger, D. Goeke. The electric vehicle-routing problem with time windows and recharging stations. *Transportation Science*, 2014.
2. M. Keskin, B. Çatay. Partial recharge strategies for the electric vehicle routing problem with time windows. *Transportation Research Part C*, 2016.
3. A. Montoya, C. Guéret, J. E. Mendoza, J. G. Villegas. The electric vehicle routing problem with nonlinear charging function. *Transportation Research Part B*, 2017.
4. M. Nazari, A. Oroojlooy, L. Snyder, M. Takáč. Reinforcement learning for solving the vehicle routing problem. *NeurIPS*, 2018.
5. W. Kool, H. van Hoof, M. Welling. Attention, learn to solve routing problems! *ICLR*, 2019.
6. B. Lin, B. Ghaddar, J. Nathwani. Deep reinforcement learning for the electric vehicle routing problem with time windows. *IEEE T-ITS*, 2022.
7. J. Schulman et al. Proximal policy optimization algorithms. arXiv:1707.06347, 2017.
8. S. Huang, S. Ontañón. A closer look at invalid action masking in policy gradient algorithms. *FLAIRS*, 2022.
9. M. Zaheer et al. Deep Sets. *NeurIPS*, 2017.
