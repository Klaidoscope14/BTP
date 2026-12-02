# Plan A: batched Rust simulator for training (SB3 and PPO unchanged)

Status: **done, 2 Dec 2026** (A1–A6). AWS acceptance (run 10): the Rust-env model is
identical to the SB3 `--subproc` model (same weights, same results).
Results: RL-Engine/PLAN.md, section "Plan A: batched Rust training env". Measured gain:
15–17% (no traffic) and 19–21% (traffic) less training time; outputs bit-identical.

## 1. Goal
Make training faster by replacing the 8 Python simulator processes (and the
pipes between them) with **one Rust object that steps all 8 environments in a
single call**. PPO, the network, VecNormalize, the evaluation callback, the
saved files and every script stay exactly as they are.

## 2. Measured starting point (2 Dec 2026, this Mac, encoder model, 8 envs)

Per 32,768 training steps:

| | Collecting experience | PPO update | Total | Steps/s |
|---|---|---|---|---|
| No traffic (v7w-type) | 6.5 s | 9.6 s | 16.1 s | 2,026 |
| Traffic + λ (v8-type) | 14.6 s | 9.6 s | 24.2 s | 1,355 |

One rollout step (all 8 envs) and what it is made of:

| | No traffic | Traffic |
|---|---|---|
| Whole rollout step | 1.59 ms | 3.56 ms |
| Network decision (batch of 8, stays in Python/PyTorch) | 0.49 ms | 0.49 ms |
| One env step in Python, incl. observation | 0.121 ms | 0.215 ms |
| One episode reset in Python | 0.90 ms | 6.67 ms (5.2 ms of it: building the synthetic traffic tables) |
| Steps per episode | ~26 | ~26 |
| The rest: pipes, process switching, SB3 bookkeeping | ~0.9 ms | ~2 ms |

So A has to remove the pipes, move the step + observation into Rust, and,
under traffic, build the traffic tables in Rust.

## 3. Design

```
SB3 MaskablePPO ──► VecNormalize ──► RustVecEnv (new, Python, SB3 VecEnv interface)
                                        │  step(actions)  ──► evrp_core.BatchEnv.step  (Rust: all 8 envs)
                                        │                     simulate, reward, totals, observation, mask
                                        │  on episode end ──► EVRPEnv.reset() in Python (same random
                                        │                     maps / routes / windows as today, same seeds)
                                        │                     ──► export_episode() ──► BatchEnv.load(i, …)
                                        └  action_masks()  ──► masks from the last Rust step (no extra call)
```

- **Episode generation stays in Python** (`EVRPEnv.reset`): same random generators and
  seeds, so the Rust path produces **exactly the same episodes** as today. This is what makes
  a strict step-by-step equivalence test possible and keeps all results comparable.
- **New in Rust** (`rust/evrp_core/src/env.rs`), reusing the existing `Problem` (transition +
  mask):
  - episode state and step bookkeeping (battery, time, totals, lateness, death penalty,
    completion bonus)
  - the station-encoder observation, a port of `_get_obs`, `_encoder_obs`, `_price_view`,
    `_legs_ahead`, `_physics_features`, arrival estimates and window features, in float32
    with the same operation order
  - the synthetic traffic tables: Python still draws the random numbers (cheap, so the tables
    stay bit-identical); Rust does the heavy part (speeds, energy factors, FIFO repair,
    shortest paths) and keeps the tables inside Rust instead of copying them back. Road
    tables loaded from a file (New Delhi) are passed once and shared.
- **New in Python:** `envs/rust_vec_env.py` (VecEnv wrapper with auto-reset, Monitor-style
  episode stats, end-of-episode summary in `info`, `terminal_observation`), and
  `EVRPEnv.export_episode()`.
- **train.py:** new flag `--vec rust` (default stays `subproc`/`dummy`). The evaluation env
  during training stays Python (it runs rarely).

## 4. Scope
**In:** station-encoder models (v6, v7, v7w, v8 configurations) with every feature they
train with: partial charging and clamp, safety mask, all window modes, late penalties,
physics, city units, λ fixed or as an input, synthetic traffic, road tables from a file,
random maps with 3–10 stations, map-mix, curriculum.

**Out:** the older flat-input models (v1–v5; they keep the Python env), evaluation scripts,
the exact solver, PPO itself. `--vec rust` with a flat-input model gives a clear error.

## 5. Checks (gates)
1. **Step-by-step equivalence:** `RustVecEnv` and the current Python envs, same seeds, run
   side by side over hundreds of episodes for every feature combination (windows × physics ×
   λ × traffic off / synthetic / file). Observations equal (target: bit-identical float32;
   tolerance 1e-6), masks and done flags identical, rewards and summaries within 1e-9, same
   terminal observations.
2. **Training equivalence:** two PPO updates with the same seed through both paths give the
   same network weights.
3. **Speed:** measured steps/s, no traffic and traffic, against section 6.
4. **Acceptance on AWS:** retrain v7w (seed 1) with `--vec rust`; its test gaps match the
   SB3 v7w from run 8 within seed noise.
5. Full pytest suite still passes; nothing changes when `--vec` is not given.

## 6. Expected gain (revised with the reset measurement)
Rollout step with A: network 0.49 ms + SB3 bookkeeping ~0.25 ms + Rust step for 8 envs
~0.03 ms + Python resets spread over the episode ~0.15–0.35 ms ≈ **0.9–1.1 ms** (no traffic),
**1.0–1.3 ms** (traffic, with the tables built in Rust).

| Model | Today per 2M steps (AWS) | With A | Time saved |
|---|---|---|---|
| v7w (no traffic) | ~30 min | **25–26.5 min** | **12–17%** (1.15–1.2×) |
| v8 (traffic) | ~31 min | **18–19.5 min** | **38–43%** (1.6–1.75×) |

These are slightly lower than the earlier 18–24% / 45–49%, because the resets (episode
generation) stay in Python to keep episodes identical. The PPO update (~60% of no-traffic
training) is untouched by A. A GPU for the update is a separate, later step.

## 7. Milestones
| # | Work | Done when | Effort |
|---|---|---|---|
| A1 | Rust episode state, step, reward, totals, observation | builds; obs of one episode equals Python | 2–3 days |
| A2 | `export_episode`, `BatchEnv.load`, `RustVecEnv` (auto-reset, infos, masks) | SB3 trains with `--vec rust` | 1 day |
| A3 | Equivalence tests for every feature combination (gates 1, 2) | pass in pytest | 1 day |
| A4 | Traffic tables in Rust from Python's random draws; shared file tables | bit-identical tables; traffic speed gate | 1 day |
| A5 | `train.py --vec rust`, speed benchmark, README/PLAN, cloud script | gate 3 | 0.5 day |
| A6 | AWS acceptance run (v7w seed 1) | gate 4 | 0.5 day + ~1 h AWS |
| | **Total** | | **~6–7 working days** |

Per your working convention, A1–A5 are written first and then tested in one batch (A3),
before the AWS run.

## 8. Risks
- A **second Rust copy of the observation code** must stay in sync with the Python one. Gate 1
  runs in pytest, so any change to `_get_obs` that isn't mirrored fails the tests at once.
- Floating-point order in the observation: some float32 values may differ in the last bit. If
  bit-identity isn't reachable for a feature, a 1e-6 tolerance is used and training
  equivalence (gate 2) is checked with a tolerance instead.
- Gain is modest for no-traffic models (12–17%), larger with traffic (38–43%).
