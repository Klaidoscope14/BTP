# Plan: training in C++ (option B), simulator + PPO with LibTorch

Status: **proposal, waiting for approval**. Nothing below is implemented yet.

## 1. Why, and what to expect (measured 2 Dec 2026)

Encoder model (v7 settings: city maps, physics inputs, windows, no traffic),
8 environments, MaskablePPO, this Mac (4 performance cores):

| Part of training | Time per 32,768 steps | Share | Can C++ speed it up? |
|---|---|---|---|
| Collecting experience (simulator + pipes + policy forward) | 6.5 s | **40%** | yes, 10–20× |
| PPO update (10 epochs × 64 minibatches of 256, forward + backward + Adam) | 9.6 s | **60%** | only ~1.2× on CPU |
| Total | 16.1 s (2,026 steps/s) | | |

The PPO update is almost pure network maths: a bare forward + backward + Adam
step on one minibatch takes 6–8 ms, which already accounts for the whole update
time. SB3's Python bookkeeping adds almost nothing. LibTorch in C++ runs the
**same kernels**, so moving the update to C++ only removes the Python
per-operation overhead (~20%).

Projected training speed (steps/s, same hyperparameters):

| Setup | No traffic (v7) | Synthetic traffic (v8) |
|---|---|---|
| Today (SB3) | ~2,000 | ~1,060 |
| **B on CPU** (C++ simulator + C++ PPO) | ~4,000 (**2×**) | ~3,500 (**3×**) |
| **B + GPU for the update** (CUDA on AWS) | ~8,000+ (**4×+**) | ~7,000+ (**6×+**) |
| A (Rust simulator, keep SB3) for comparison | ~3,300 (1.6×) | ~2,800 (2.6×) |

This corrects the earlier estimate of 20–50× for B, which only counted the
simulator. A GPU is the main lever for the update. On this Mac, Apple's GPU
already runs a minibatch 2.5× faster than the CPU (2.5 vs 6.1 ms), and an AWS
CUDA GPU should be faster still.

## 2. What B builds

```
RL-Engine/cpp/                       (new, CMake; links the LibTorch that ships inside pip torch)
├── core/        episode.hpp/.cpp    one episode's data: map, route, prices, windows, traffic tables
│                sim.hpp/.cpp        transition (simulate, charge target, taper, load, windows, λ, traffic)
│                mask.hpp/.cpp       min-battery table + action mask (port of the Rust MaskEngine)
│                obs.hpp/.cpp        station-encoder observation (global part + 12 station rows,
│                                    physics and λ inputs), float32, identical to EVRPEnv._get_obs
├── gen/         generator.hpp/.cpp  random maps, prices, visit orders, windows, synthetic traffic,
│                                    curriculum, map-mix with fixed maps loaded from JSON / .npz
├── rl/          vec_env.hpp/.cpp    N environments stepped in one call (thread pool), auto-reset
│                normalize.hpp/.cpp  running obs mean/std + reward scaling (as VecNormalize)
│                policy.hpp/.cpp     StationEncoderNet + StationActionHead (same layers, same names)
│                ppo.hpp/.cpp        rollout buffer, GAE, masked categorical, clipped PPO, Adam,
│                                    grad clipping, orthogonal init: the SB3 defaults we use
│                train_main.cpp      `evrp_train` CLI: JSON config, curriculum, eval, checkpoints, logs
├── py/          bindings.cpp        Python module `evrp_cpp` (pybind11 from torch's headers):
│                                    load an episode from Python, step / mask / obs, for tests
└── CMakeLists.txt
RL-Engine/cpp_bridge.py              config from train.py flags -> JSON; import C++ weights into an
                                     SB3 MaskablePPO .zip + vec_normalize.pkl
```

## 3. Scope

**In scope (what v7 / v7w / v8 training uses):**
- Station-encoder models (v6 architecture, Deep Sets pooling), up to 12 stations, 5 charge levels.
- Every environment feature those models train with: partial charging and clamp, safety mask,
  time windows (fixed, random, one-day city windows), late penalties, physics (load-dependent
  energy, tapered charging, service time), city units, cost of time λ (fixed or as an input),
  synthetic traffic, and road tables from a file (New Delhi .npz).
- Random maps with 3–10 stations, map-mix with a fixed map, the 10 → 20 → 30 curriculum.
- PPO exactly as configured in train.py: lr 3e-4, 2048 steps × envs, batch 256, 10 epochs,
  γ 0.99, λ_GAE 0.95, clip 0.2, entropy 0.01, value coef 0.5, max grad norm 0.5,
  per-minibatch advantage normalisation, obs/reward normalisation with clip 10.
- Evaluation during training (best model by validation cost), checkpoints, CSV logs.
- Output that `evaluate.py`, `density.py` and every existing script load unchanged
  (SB3 .zip + vec_normalize.pkl via the importer).
- CPU everywhere; CUDA GPU on AWS for the update (optional flag); Apple GPU (MPS) if LibTorch
  supports it on this Mac's build.

**Out of scope (stays in Python):**
- Older flat-input models (v1–v5), the attention encoder variant, warm start from v2 weights
  (`--init-from`).
- Evaluation, baselines, the exact solver (already Rust), density benchmark, plots, SUMO pipeline.
- Bit-identical episode generation: the C++ generator uses its own random numbers, so
  training episodes differ from Python's (statistically the same). Test routes are still
  generated and evaluated by the Python code, so results stay comparable with all earlier ones.

## 4. How it fits in

- `python train.py ... --backend cpp` writes the config, runs `cpp/build/evrp_train`, then
  imports the weights. Same folders, same files, same `train_config.json`. The default
  stays `--backend sb3`, so nothing existing changes.
- `evaluate.py` and all reports work unchanged on C++-trained models.
- AWS: `cloud_jobs.sh` builds the C++ trainer with CMake (about 1–2 min, like the Rust build),
  and can use a GPU instance (e.g. g5/g6 spot) for C++ training jobs.
- Tests (pytest, through `evrp_cpp`): see section 5.

## 5. Checks before trusting it (gates)

1. **Simulator equivalence:** for the same episode (built in Python, passed to C++), every
   observation, mask, reward, done flag and info value matches `EVRPEnv` over thousands of
   random steps, with every feature combination (windows × physics × λ × traffic).
   Tolerance 1e-6 (float32 observations), exact for masks.
2. **Generator check:** C++ and Python random episodes have the same distributions
   (route lengths, prices, station counts, window widths, traffic slow-downs), compared by
   summary statistics.
3. **Network equivalence:** the same weights give the same logits and values in C++ and in
   the SB3 policy (importer round trip).
4. **PPO check:** on a fixed small task, C++ PPO and SB3 learn at the same rate (several seeds).
5. **Final acceptance:** retrain v7w (2 seeds) with C++; on the usual test sets with the exact
   optimum, the gaps match SB3's v7w within seed noise (e.g. 25–30 stops with windows
   1.2–1.5%), and steps/s meet section 1's projection.

## 6. Milestones

| # | Milestone | Done when | Effort |
|---|---|---|---|
| M0 | CMake project builds against pip torch's LibTorch on Mac and AWS (arm64 + x86); `evrp_cpp` imports | hello-world tensor op from Python and the CLI | 1 day |
| M1 | Simulator core: episode, transition, mask, observation (no generator) | gate 1 passes for all feature flags | 4–5 days |
| M2 | Generator: random maps, orders, windows, synthetic traffic, file-based road tables, curriculum, map-mix | gate 2 passes | 3 days |
| M3 | Vectorised env + normalisation | 8–64 envs stepped per call; speed measured | 1–2 days |
| M4 | Policy + PPO + eval/checkpoints + importer | gates 3 and 4 pass | 5–6 days |
| M5 | `train.py --backend cpp`, cloud build, GPU flag, docs | one full v7w training on AWS | 2 days |
| M6 | Acceptance run (v7w × 2 seeds, v8 × 1) and write-up in PLAN.md | gate 5 passes | 1–2 days (mostly AWS time) |
| | **Total** | | **~3–4 weeks** |

Each milestone is usable on its own. After M1, the C++ simulator could already
replace the Python one inside SB3 (that is option A, done in C++) if B is stopped early.

## 7. Risks

- **Effort vs gain:** 3–4 weeks for 2–4× on CPU. Most of the extra gain needs a GPU.
- **A third copy of the transition model** (Python reference, Rust solver/mask, C++ trainer):
  every future environment change has to be made three times. Gate 1 runs in pytest, so drift
  is caught at once.
- **SB3 details:** small differences (normalisation updates, how truncated episodes are
  bootstrapped, initialisation gains) can change learning quality. Gate 4 compares learning
  curves to catch this.
- **Deadlines:** the report and final evaluation are close. Starting B now means the
  project's main results stay on the SB3 models until M6 passes.

## 8. Decisions needed before starting

1. Go ahead with full B (3–4 weeks), or a smaller first step:
   - **B-lite**: M0 + M1 + M3 only, i.e. the C++ simulator plugged into SB3 (≈1.5–2.5×, ~1.5 weeks), plus
   - **GPU update**: run SB3's update on a CUDA GPU (or Apple's on the Mac), which is a
     configuration change and should give most of the remaining gain at almost no cost.
2. GPU on AWS for training (g5/g6 spot, roughly $0.4–0.8/h) acceptable?
3. Keep SB3 as the default and the reference (recommended), with C++ as an opt-in backend.
