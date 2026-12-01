"""
Performance profile of the RL engine: where does the time go?

    python benchmarks/profile_engine.py                     # full report (~5 min)
    python benchmarks/profile_engine.py --quick             # smaller, ~1 min
    python benchmarks/profile_engine.py --sections solver --label rust --solver-backend rust

Sections (all on examples/large_map.json, validation seeds so nothing touches the test set):
  env     one environment step (action mask + step + observation): ms/step and
          the most expensive functions (cProfile)
  agent   the trained model planning a route: ms per decision and per route
  train   a short real training run (same hyperparameters as train.py), split
          into rollout time (environments + policy forward) and update time
          (PPO gradient steps)
  eval    one evaluation episode per method (agent and each baseline)
  solver  exact solver time, search nodes and nodes/s by route length

Writes outputs/profile/<label>.json and <label>.md. Rerun after every
optimisation with a new --label to get before/after numbers.
"""

import argparse
import cProfile
import inspect
import io
import json
import os
import platform
import pstats
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np  # noqa: E402

from envs.evrp_env import VAL_SEED_START, EVRPEnv, env_kwargs_from_config  # noqa: E402
from utils.world import load_world  # noqa: E402

MAP = "examples/large_map.json"
MODEL_DIR = "models/saved_weights"


def model_env_kwargs():
    with open(os.path.join(MODEL_DIR, "train_config.json")) as f:
        return env_kwargs_from_config(json.load(f))


# ────────────────────────────────────────────────────────────────────────────
# Sections
# ────────────────────────────────────────────────────────────────────────────

def profile_env(world, quick):
    episodes = 10 if quick else 40
    env = EVRPEnv(fixed_world=world, randomize_order=True, visit_range=(25, 30),
                  time_windows="random", tw_prob=0.5, seed=0, **model_env_kwargs())
    rng = np.random.default_rng(0)

    def play():
        n = 0
        for _ in range(episodes):
            env.reset()
            done = False
            while not done:
                mask = env.action_masks()
                _, _, done, _, _ = env.step(int(rng.choice(np.flatnonzero(mask))))
                n += 1
        return n

    play()                                   # warm-up
    t = time.perf_counter()
    n = play()
    ms = (time.perf_counter() - t) / n * 1e3

    prof = cProfile.Profile()
    prof.enable()
    play()
    prof.disable()
    stats = pstats.Stats(prof)
    total = sum(v[2] for v in stats.stats.values())   # total own time
    top = sorted(stats.stats.items(), key=lambda kv: kv[1][2], reverse=True)[:8]
    funcs = [{"function": f"{os.path.basename(k[0])}:{k[2]}", "calls": v[1],
              "own_share": round(v[2] / total, 3)} for k, v in top]
    return {"ms_per_step": round(ms, 4), "steps_timed": n, "top_functions": funcs}


def profile_agent(world, quick):
    from evaluate import load_agent, run_episode
    routes = 10 if quick else 30
    factory = lambda ep: EVRPEnv(fixed_world=world, randomize_order=True,  # noqa: E731
                                 visit_range=(25, 30), world_seed_pool=[VAL_SEED_START + ep],
                                 **model_env_kwargs())
    policy = load_agent(os.path.join(MODEL_DIR, "ppo_evrp_final.zip"),
                        os.path.join(MODEL_DIR, "vec_normalize.pkl"), factory(0))
    run_episode(factory(0), policy)          # warm-up
    t = time.perf_counter()
    decisions = 0
    for ep in range(routes):
        env = factory(ep)
        run_episode(env, policy)
        decisions += len(env.mandatory_sequence)
    dt = time.perf_counter() - t
    return {"ms_per_route": round(dt / routes * 1e3, 2),
            "ms_per_decision": round(dt / decisions * 1e3, 3),
            "routes": routes, "route_length": "25-30 customers"}


def profile_train(world, quick, n_envs):
    from sb3_contrib.common.wrappers import ActionMasker  # noqa: F401 (import check)
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

    from train import make_model

    steps = 2048 * n_envs * (2 if quick else 5)

    class Timer(BaseCallback):
        def __init__(self):
            super().__init__()
            self.rollout, self.update, self._t = 0.0, 0.0, None
            self._last_end = None

        def _on_rollout_start(self):
            now = time.perf_counter()
            if self._last_end is not None:
                self.update += now - self._last_end
            self._t = now

        def _on_rollout_end(self):
            now = time.perf_counter()
            self.rollout += now - self._t
            self._last_end = now

        def _on_training_end(self):
            if self._last_end is not None:
                self.update += time.perf_counter() - self._last_end

        def _on_step(self):
            return True

    ek = model_env_kwargs()

    def mk(i):
        def _init():
            return Monitor(EVRPEnv(fixed_world=world, randomize_order=True, visit_range=(15, 30),
                                   time_windows="random", tw_prob=0.5, seed=i, **ek))
        return _init

    venv = VecNormalize(SubprocVecEnv([mk(i) for i in range(n_envs)]), clip_obs=10.0)
    model = make_model(venv, seed=0, verbose=0)
    timer = Timer()
    t = time.perf_counter()
    model.learn(total_timesteps=steps, callback=timer)
    wall = time.perf_counter() - t

    # Split one rollout step into its parts, timed separately on the same vec env:
    #   env_step   venv.step (environment compute in the workers + pipe traffic)
    #   masks      env_method("action_masks"): the extra round trip MaskablePPO makes
    #   forward    the policy network on the batch of n_envs observations
    import torch
    from sb3_contrib.common.maskable.utils import get_action_masks
    k = 300
    obs = venv.reset()
    rng = np.random.default_rng(0)
    t_env = t_mask = t_fwd = 0.0
    for _ in range(k):
        a = time.perf_counter()
        masks = get_action_masks(venv)
        b = time.perf_counter()
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32)
            model.policy(obs_t, action_masks=masks)
        c = time.perf_counter()
        acts = np.array([rng.choice(np.flatnonzero(m)) for m in masks])
        obs, _, _, _ = venv.step(acts)
        d = time.perf_counter()
        t_mask += b - a
        t_fwd += c - b
        t_env += d - c
    venv.close()
    per = {"env_step_ms": round(t_env / k * 1e3, 3), "masks_ms": round(t_mask / k * 1e3, 3),
           "forward_ms": round(t_fwd / k * 1e3, 3)}
    tot = sum(per.values())
    per.update({f"{key[:-3]}_share": round(v / tot, 3) for key, v in list(per.items())})
    return {"steps": steps, "n_envs": n_envs, "wall_s": round(wall, 2),
            "rollout_step_breakdown": per,
            "steps_per_s": round(steps / wall),
            "rollout_s": round(timer.rollout, 2), "update_s": round(timer.update, 2),
            "rollout_share": round(timer.rollout / wall, 3),
            "update_share": round(timer.update / wall, 3),
            "minutes_per_2M_steps": round(2_000_000 / (steps / wall) / 60, 1)}


def profile_eval(world, quick):
    from evaluate import BASELINES, load_agent, run_episode
    routes = 5 if quick else 20
    factory = lambda ep: EVRPEnv(fixed_world=world, randomize_order=True,  # noqa: E731
                                 visit_range=(25, 30), world_seed_pool=[VAL_SEED_START + ep],
                                 **model_env_kwargs())
    methods = {"PPO Agent": load_agent(os.path.join(MODEL_DIR, "ppo_evrp_final.zip"),
                                       os.path.join(MODEL_DIR, "vec_normalize.pkl"), factory(0)),
               **BASELINES}
    out = {}
    for name, policy in methods.items():
        t = time.perf_counter()
        for ep in range(routes):
            run_episode(factory(ep), policy)
        out[name] = round((time.perf_counter() - t) / routes * 1e3, 1)
    return {"ms_per_episode": out, "routes": routes,
            "note": "evaluate.py runs these one after another on one core"}


def profile_solver(world, quick, backend, time_limit, sizes=None):
    from utils.optimal_solver import solve_optimal
    sizes = sizes or ((6, 10, 14, 18) if quick else (6, 8, 10, 12, 14, 16, 18, 20, 22, 24))
    routes = 3
    kw = {}
    if backend and "backend" in inspect.signature(solve_optimal).parameters:
        kw["backend"] = backend
    rows = []
    for k in sizes:
        res = []
        for ep in range(routes):
            env = EVRPEnv(fixed_world=world, randomize_order=True, visit_range=(k, k),
                          world_seed_pool=[VAL_SEED_START + ep], time_windows="off",
                          **{kk: v for kk, v in model_env_kwargs().items()
                             if kk != "time_windows"})
            r = solve_optimal(env, time_limit=time_limit, **kw)
            res.append(r)
        secs = [r.seconds for r in res]
        nodes = [r.nodes for r in res]
        rows.append({"customers": k, "mean_s": round(float(np.mean(secs)), 3),
                     "max_s": round(float(np.max(secs)), 3),
                     "mean_nodes": int(np.mean(nodes)),
                     "nodes_per_s": int(sum(nodes) / max(sum(secs), 1e-9)),
                     "proven": f"{sum(r.proven for r in res)}/{routes}",
                     "costs": [round(r.cost, 4) for r in res]})
        print(f"    solver {k:2d} customers: mean {rows[-1]['mean_s']:.3f}s, "
              f"{rows[-1]['nodes_per_s']:,} nodes/s, proven {rows[-1]['proven']}", flush=True)
        if max(secs) >= time_limit:
            break                            # longer routes would only hit the limit
    return {"backend": kw.get("backend", "python"), "routes_per_size": routes,
            "time_limit_s": time_limit, "rows": rows}


# ────────────────────────────────────────────────────────────────────────────
# Report
# ────────────────────────────────────────────────────────────────────────────

def to_markdown(rep):
    L = [f"# Engine profile: {rep['label']}", "",
         f"{rep['machine']} · {rep['when']} · {'quick' if rep['quick'] else 'full'} run", ""]
    if "env" in rep:
        e = rep["env"]
        L += ["## Environment step", f"**{e['ms_per_step']} ms** per step "
              f"(action mask + step + observation, {e['steps_timed']} steps)", "",
              "| Function | Calls | Share of env time |", "|---|---|---|"]
        L += [f"| `{f['function']}` | {f['calls']:,} | {100 * f['own_share']:.0f}% |"
              for f in e["top_functions"]] + [""]
    if "agent" in rep:
        a = rep["agent"]
        L += ["## Agent inference", f"{a['ms_per_route']} ms per route "
              f"({a['route_length']}), {a['ms_per_decision']} ms per decision", ""]
    if "train" in rep:
        t = rep["train"]
        L += ["## Training", f"{t['steps']:,} steps with {t['n_envs']} environments in "
              f"{t['wall_s']} s → **{t['steps_per_s']:,} steps/s** "
              f"(≈ {t['minutes_per_2M_steps']} min per 2M steps)", "",
              "| Phase | Seconds | Share |", "|---|---|---|",
              f"| Rollout (environments + policy forward) | {t['rollout_s']} | "
              f"{100 * t['rollout_share']:.0f}% |",
              f"| Update (PPO gradient steps) | {t['update_s']} | "
              f"{100 * t['update_share']:.0f}% |", ""]
        b = t.get("rollout_step_breakdown")
        if b:
            L += [f"One rollout step ({t['n_envs']} environments at once), timed part by part:", "",
                  "| Part | ms | Share |", "|---|---|---|",
                  f"| Environment step in the workers + pipe traffic | {b['env_step_ms']} | "
                  f"{100 * b['env_step_share']:.0f}% |",
                  f"| Fetching action masks (extra round trip) | {b['masks_ms']} | "
                  f"{100 * b['masks_share']:.0f}% |",
                  f"| Policy forward pass | {b['forward_ms']} | {100 * b['forward_share']:.0f}% |", ""]
    if "eval" in rep:
        ev = rep["eval"]
        L += ["## Evaluation (one episode, 25-30 customers)",
              "| Method | ms/episode |", "|---|---|"]
        L += [f"| {k} | {v} |" for k, v in ev["ms_per_episode"].items()]
        L += ["", ev["note"], ""]
    if "solver" in rep:
        s = rep["solver"]
        L += [f"## Exact solver ({s['backend']}, {s['routes_per_size']} routes per size, "
              f"no time windows)", "| Customers | Mean s | Max s | Nodes | Nodes/s | Proven |",
              "|---|---|---|---|---|---|"]
        L += [f"| {r['customers']} | {r['mean_s']} | {r['max_s']} | {r['mean_nodes']:,} | "
              f"{r['nodes_per_s']:,} | {r['proven']} |" for r in s["rows"]] + [""]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser(description="Profile the RL engine")
    p.add_argument("--sections", default="env,agent,train,eval,solver")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--label", default="baseline")
    p.add_argument("--solver-backend", default=None,
                   help="Passed to solve_optimal(backend=...) when it supports one")
    p.add_argument("--solver-time-limit", type=float, default=120.0)
    p.add_argument("--solver-sizes", default=None,
                   help="Comma-separated route lengths for the solver section, e.g. 6,10,20,30")
    p.add_argument("--envs", type=int, default=8, help="Environments in the training section")
    p.add_argument("--out", default="outputs/profile")
    args = p.parse_args()

    world = load_world(MAP)
    rep = {"label": args.label, "quick": args.quick,
           "when": time.strftime("%Y-%m-%d %H:%M"),
           "machine": f"{platform.machine()} {platform.system()}, {os.cpu_count()} cores, "
                      f"Python {platform.python_version()}"}
    sections = [s.strip() for s in args.sections.split(",")]
    runners = {
        "env": lambda: profile_env(world, args.quick),
        "agent": lambda: profile_agent(world, args.quick),
        "train": lambda: profile_train(world, args.quick, args.envs),
        "eval": lambda: profile_eval(world, args.quick),
        "solver": lambda: profile_solver(world, args.quick, args.solver_backend,
                                         args.solver_time_limit,
                                         [int(x) for x in args.solver_sizes.split(",")]
                                         if args.solver_sizes else None),
    }
    for s in sections:
        print(f"[{s}] ...", flush=True)
        t = time.perf_counter()
        rep[s] = runners[s]()
        print(f"[{s}] done in {time.perf_counter() - t:.1f}s", flush=True)

    os.makedirs(args.out, exist_ok=True)
    base = os.path.join(args.out, args.label)
    with open(base + ".json", "w") as f:
        json.dump(rep, f, indent=2)
    with open(base + ".md", "w") as f:
        f.write(to_markdown(rep))
    print(f"\nReport: {base}.md")
    print(to_markdown(rep))


if __name__ == "__main__":
    main()
