# Hand-over: where the project stands (2 Dec 2026, 05:35 IST)

Read this first when picking the work up with no other context. Then:
`RL-Engine/PLAN.md` (full technical record, every table) and
`docs/PROJECT_LOG.md` (phases, versions, results, decisions, references).

## 1. The project in three sentences
An electric delivery van drives a **fixed, user-given order of customers**
and back to the depot; charging stations have **hourly prices**. On every
leg it decides whether to detour to a station and **how much to charge**,
to minimise distance + charging cost (+ lateness, + optionally the cost of
time). A MaskablePPO agent learns this; an **exact branch-and-bound solver**
(Python + a step-for-step identical Rust port) gives the true optimum to
measure against.

Student: Chaitanya Saagar (2301CS77), supervisor Prof. Arijit Mondal, CSE,
IIT Patna. Git remote: github.com/Klaidoscope14/BTP (private).

## 2. Repository map
| Path | What |
|---|---|
| `Manual-Simulation/` | Phase 1: brute force (toy world) and the smart heuristic |
| `RL-Engine/envs/evrp_env.py` | Gymnasium environment: transition model, mask, observation |
| `RL-Engine/utils/world.py` | Maps, JSON I/O, physics (Track 3), travel interface (Track 4), `CITY_PARAMS` |
| `RL-Engine/utils/traffic.py` | `RoadNetwork` traffic tables, FIFO interpolation, `synthetic_network` |
| `RL-Engine/utils/optimal_solver.py` | Exact solver (Python) + bridge to Rust |
| `RL-Engine/rust/evrp_core/` | Rust solver (build: `maturin develop --release` in the venv) |
| `RL-Engine/policies/station_encoder.py` | v6/v7 network (shared per-station MLP, DeepSets) |
| `RL-Engine/train.py`, `evaluate.py` | Training (MaskablePPO) and benchmarking (+ `--optimal`) |
| `RL-Engine/traffic/` | SUMO pipeline for New Delhi (Track 4 phase 4) |
| `RL-Engine/benchmarks/density.py` | Track 5 density benchmark; `profile_engine.py` = Track 1 |
| `RL-Engine/cloud/` | AWS spot scripts: `cloud_jobs.sh` (train + evaluate + density), `cloud_eval.sh`, `cloud_sumo.sh` (New Delhi SUMO pipeline, x86) |
| `RL-Engine/tests/` | `test_engine.py` (62) + `test_tracks.py` (28): **90 tests, all pass** |
| `RL-Engine/models/saved_weights/` | Shipped model **v6** (v5 in `models/archive/v5_whole_graph/`) |
| `RL-Engine/models/experiments/` | Every other model + `cloud_run1..5_logs/` (AWS results) |
| `RL-Engine/examples/` | `sample_map`, `large_map`, `sample_map_tw`, `sample_map_physics`, `city_map`, `city_large_map` |
| `presentation/presentation.pdf` | **End-term deck submitted** (29 slides, Beamer) |
| `presentation/endterm/` | Deck source: `main.tex`, `localtheme.tex`, `figures/`, `make_figures.py` |
| `docs/` | `PROJECT_LOG.md` (report material), this file |

Setup: `cd RL-Engine && source .venv/bin/activate` (Python 3.14, packages in
`requirements-lock.txt`); tests: `python -m pytest tests -q` (~3 min).
LaTeX: `tectonic -X compile presentation/endterm/main.tex` (Tectonic via Homebrew).

## 3. State of every track
| Track | Status |
|---|---|
| 1 Performance | Done: profiling, parallel evaluation, Rust solver (~100× faster) |
| 2 Model (v6 station encoder) | Done: v6 shipped. Test gaps to optimum 10.2 / 20.8 / 21.4 / 28.7% (short, short+windows, long, long+windows) vs v5 16.0 / 25.3 / 25.0 / 30.9%; unseen 4–12-station maps 11–19%. Gain is the architecture, not training budget (run 4). |
| 3 Physics + realistic units | Done: load/speed energy, tapered charging, service time, km/h/$ city scenario (`CITY_PARAMS`, 40 kWh van), physics inputs (`--physics-obs`), controllable-cost gap (`CtrlGap`), one-day time windows (`--city`), km labels. **v7** (run 5): 0.9% above optimum on 25–30-stop city routes, controllable gap 7.0% (no-physics control 9.1%, v6 zero-shot 18.0%, smart rule-based 75.6%). v7 has NOT yet been retrained with the one-day windows. |
| 4 Traffic (SUMO) | Phases 1–3 done + tested: travel interface, time-dependent tables (15-min slots, several days, FIFO), synthetic traffic, cost of time λ (`--time-cost`, `--lambda-range` = λ as model input). Phase 4 (SUMO pipeline, New Delhi) coded and tested on a hand-made network; **not yet run** (SUMO not installed locally). Phase 5 (v8 training) and 6 (docs/results) open. |
| 5 Density | Done (first look): `benchmarks/density.py`; stop density = map size, station density = stations/km². v6, city units: dense 16 km city 0%; 36 km map v6 5.0 / 3.5 / 1.6% (3/6/12 stations) vs smart 12.5 / 12.3 / 7.9%. Full run (more routes, v7, traffic) open. |
| 6 Visualisation | Not started (static plots only; ONNX export, interactive engine) |
| 7 AWS deployment | Only spot training exists (Lambda API, S3/CloudFront, budget alert open) |

## 3b. Runs in flight (launched 2 Dec 2026, ~05:20 IST)
| Run | Instance | What | Results |
|---|---|---|---|
| `run6` | `i-0a88263bb00359208` c8g.48xlarge | train v7w_s1/s2 (v7 + one-day windows), v8_s1/s2 (synthetic traffic + λ input), v8_lam10_s1 (fixed λ=10); evaluate city + traffic families; full density run (v7w, v7w+windows, v8+traffic) | `s3://btp-evrp-runs-65b699/run6/` → `models/experiments/`, `cloud_run6_logs/summary.txt` |
| `run6sumo5` | `i-09b4c8c4fee3d4c24` c7i.16xlarge | New Delhi: OSM → netconvert → 6 SUMO days → `examples/delhi_map.{json,npz}` | `s3://btp-evrp-runs-65b699/run6sumo5/out/` |
Earlier SUMO attempts `run6sumo` (missing X11 libs, Overpass 406 without a User-Agent) and `run6sumo2`
(missing libatomic) `run6sumo3` (Overpass HTTP 504 on one big query) and `run6sumo4` (504 even for 4 km tiles; stopped) failed;
`cloud_sumo.sh` now installs the libraries (checked with `ldd`), and `build_network.py --pbf` cuts the box out of
Geofabrik's Northern India extract with pyosmium (tested locally: 18,833 roads, 74 stations, netconvert OK),
with Overpass tiles only as the fallback.
Both instances terminate themselves (5 h failsafe). Pull with the commands in section 7, then fill
the v7w / v8 / density results into `PLAN.md`, `docs/PROJECT_LOG.md` and both decks.

Outcome: run 6 trained all models but hit its 5-hour failsafe during the λ > 0 evaluation, so the
models were not uploaded; all finished logs are in `models/experiments/cloud_run6_logs/` and summarised
in PLAN.md (AWS run 6 results). `run6sumo5` built the New Delhi network (`run6sumo5/out/traffic/delhi.net.xml`)
but stopped listing charging stations: sumolib needs `pyproj` for lon/lat conversion (add it to the install).

Rerun (launched 2 Dec 2026, 10:21 IST): `run7` (`i-0a1f8823f45cab98b`, c8g.48xlarge) retrains the five
run-6 models with today's code (Rust mask, tighter λ bound), uploads the models right after training,
caps each evaluation at 3 h (λ > 0 sets: 30 routes, 120 s solver limit); `run7sumo` (`i-07f8fcd0bf230a340`)
repeats New Delhi with `pyproj` installed. Results: `s3://btp-evrp-runs-65b699/run7/`, `.../run7sumo/out/`.

## 3c. State at 2 Dec 2026, 20:20 IST (latest)
- **run8 done** (all 5 models + every evaluation, `models/experiments/cloud_run8_logs/summary.txt`;
  results in PLAN.md "AWS run 8 results"). v7w reproduced run 6 exactly. With a price on time,
  v8 is 3.4–5.7% from the optimum vs v7w 8.5–11.4% and the rule 18–20%.
- **run8sumo done**: New Delhi tables + map in `examples/delhi_map.{json,npz}` (49 nodes, 6 days).
  Big SUMO files stay in S3 (`run8sumo/out/traffic/`, git-ignored).
- **Speed work done today**: parallel exact solver (`--solver-threads`, 2.7× on 4 cores), Rust road
  tables for `build_tables.py` (24–55×), and **plan A**: `train.py --vec rust` (batched Rust env,
  bit-identical to the Python env; 15–21% less training time). Plans: `docs/PLAN_A_RUST_ENV.md`,
  `docs/PLAN_CPP_TRAINER.md` (option B, not started). 114 tests pass.
- Plan A accepted: run10 (`--vec rust`) reproduced run8's v7w_s1 exactly (same weights). Use
  `--vec rust` instead of `--subproc` for station-encoder trainings from now on (15–21% faster).
  run9 differed only because of float32 rewards (fixed). No instances left running.
- The AWS account has a GPU quota of 0 (G/VT instances); request one before any GPU work.

## 4. Next steps, in order
1. Collect run 6 and run6sumo5 (section 3b); add results to docs and decks.
2. Train v8 on the New Delhi tables (`--map examples/delhi_map.json --traffic map
   --lambda-range 0,20 --physics-obs`, station encoder, curriculum 10,20,30, 2M steps).
   Still to write: `traffic/replay.py` (TraCI check of a plan).
3. Choose v7w / v8 seeds on the validation columns; ship the better v7w as the city model.
4. Tracks 6 and 7.
5. Report (IIT Patna BTP thesis template on Overleaf) from `docs/PROJECT_LOG.md`.

## 5. Decisions already made (do not re-ask)
- Customer order is fixed and given; the agent only decides charging.
- The van always leaves the depot fully charged.
- Track 3 and later run in realistic city units (km, h, $).
- City time windows: deadline 0.25–1.5 h after a feasible arrival, 1–4 h wide.
- Track 4: New Delhi; several simulated days; λ as a model input; 15-minute slots;
  SUMO offline → tables (never SUMO inside training).
- Track 5: density = stops per km² (map size) and stations per km².
- Defaults must stay bit-identical to older results: every new feature is
  off by default (a 724-value regression snapshot checked this each time).

## 6. Working conventions (the user's preferences)
- **The user makes every git commit**; only propose a commit message.
- **Jobs over ~5 minutes run on AWS spot**, not the laptop (see section 7).
- **Code first, test in one batch** after a set of tracks is integrated.
- Deliverables (slides, report) must **not mention AI tools**; plain student voice.
- Keep documenting results in `PLAN.md` and `docs/PROJECT_LOG.md` as they
  arrive, so the report and slides are easy to write.

## 7. AWS (account via the AWS CLI / AWS MCP, region ap-south-1)
- Bucket `btp-evrp-runs-65b699`, one prefix per run (`run1`..`run5`); IAM
  instance profile `btp-evrp-runner`; all resources tagged Project=BTP-EVRP.
- Launch recipe: `RL-Engine/cloud/README.md` (Graviton spot, c8g.24xlarge or
  48xlarge in ap-south-1a, self-terminating, user-data runs the job script).
- Pull results: `aws s3 sync s3://btp-evrp-runs-65b699/<run>/models RL-Engine/models/experiments`
  and the `logs` prefix into `models/experiments/cloud_<run>_logs`.
- Never touch the unrelated instance `i-001425da1887a887e` (project "aegis").
- All BTP instances so far terminated themselves; check none is left running.

## 8. Other deliverables
- Web slide deck (animated, 18 slides, private):
  https://claude.ai/artifact/DJsxBZCmPgns87Bmdat97U. Source:
  `presentation/web_deck/project/` (`deck.json`, `deck.css`, `slides/*.html`);
  republish edits to that URL with `root` = `presentation/web_deck`. Content
  mirrors the Beamer deck up to v7 (Tracks 4–5 not yet added there).
- Mid-term slides: `presentation/midterm_slides.tex`.
