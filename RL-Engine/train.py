"""
Train a MaskablePPO agent on the fixed-order EVRP environment.

Two training modes:

  1. Known map (the professor's setting): the graph is fixed and known, and
     every episode the agent gets a different user-style visit order — a
     random subset of the map's customers in a random order.

        python train.py --map examples/sample_map.json --min-visit 4 --max-visit 12

  2. Random maps: a new synthetic map every episode (tests generalisation).

        python train.py --nc 10 --ns 6 --steps 500000

Curriculum (bigger routes step by step): train on short routes first, then
longer ones, keeping the same network and normalisation statistics:

        python train.py --map examples/large_map.json --curriculum 5,15,30 --steps 2000000

Time windows: --tw-prob 0.5 gives half the training routes random customer
time windows (always achievable), so one model handles routes with and
without windows.

Stage i trains on visit orders of ceil(frac * size_i) .. size_i customers
(--stage-min-frac, default 0.5). Steps are split between stages in
proportion to their size unless --stage-steps gives them explicitly. Each
stage saves its own model and best checkpoint in <save-dir>/stage<i>_<size>/.

The agent's observation size depends only on the number of stations, so a
model trained here can be run on any visit order (any length) over a map with
the same number of stations.
"""

import argparse
import json
import math
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from envs.evrp_env import (DEFAULT_CHARGE_LEVELS, DEFAULT_ROUTE_HORIZON,
                           EVAL_SEED_START, EVRPEnv)
from utils.world import (CITY_GRID, CITY_TW_OBS_SCALE, CITY_WINDOWS, load_world,
                         random_map_physics)


def env_kwargs(args) -> dict:
    """EVRPEnv settings that the trained model depends on. Saved in
    train_config.json so evaluate.py rebuilds the same env."""
    return {
        "price_lookahead": args.lookahead,
        "charge_levels": args.charge_levels,
        "late_penalty_fixed": args.late_fixed,
        "late_penalty_per_hour": args.late_per_hour,
        "graph_obs": not args.no_graph_obs,
        "route_horizon": args.route_horizon,
        "graph_version": args.graph_version,
        "clamp_to_finish": not args.no_clamp,
        **({"station_encoder": True, "max_stations": args.max_stations}
           if args.station_encoder else {}),
        **({"physics_obs": True} if args.physics_obs else {}),
        # Track 3: physics of the random maps (a --map carries its own)
        **random_map_physics(args.city, args.demand_range, args.world_params),
        **window_scale_kwargs(args),
        **traffic_kwargs(args),
    }


def traffic_kwargs(args) -> dict:
    """Track 4: road traffic and the cost of time (saved with the model)."""
    out = {}
    if args.traffic != "map":
        out["traffic"] = args.traffic
    if args.traffic == "synthetic":
        out["traffic_days"] = args.traffic_days
    if args.lambda_range:
        out["lambda_range"] = [float(x) for x in args.lambda_range.split(",")]
        out["lambda_obs"] = True
    elif args.time_cost:
        out["time_cost_per_hour"] = args.time_cost
    return out


def window_scale_kwargs(args) -> dict:
    """Time-window sampling and observation scale (saved with the model, so
    evaluate.py samples the same kind of windows and the model reads them the
    same way). --city: one-day delivery slots; --tw-slack / --tw-width override."""
    out = {}
    if args.city:
        out.update({k: list(v) for k, v in CITY_WINDOWS.items()})
        out["tw_obs_scale"] = CITY_TW_OBS_SCALE
    if args.tw_slack:
        out["tw_slack"] = [float(x) for x in args.tw_slack.split(",")]
    if args.tw_width:
        out["tw_width"] = [float(x) for x in args.tw_width.split(",")]
    return out


def window_kwargs(args) -> dict:
    """Training-time window sampling (not needed to run the model later)."""
    if args.tw_prob <= 0:
        return {"time_windows": "off"}
    return {"time_windows": "random", "tw_prob": args.tw_prob}


def make_env(args, base_map, seed, visit_range, world_seed_pool=None, random_map=False):
    """random_map=True (station encoder only): a fresh random map every
    episode with a random number of stations in --station-range."""
    def _init():
        common = dict(visit_range=visit_range, world_seed_pool=world_seed_pool,
                      seed=seed, **env_kwargs(args), **window_kwargs(args))
        if random_map:
            n_cust = base_map.num_customers if base_map is not None else args.nc
            env = EVRPEnv(num_customers=n_cust, grid_size=args.grid, randomize_world=True,
                          station_range=tuple(args.station_range), **common)
        elif base_map is not None:
            env = EVRPEnv(fixed_world=base_map, randomize_order=True, **common)
        else:
            env = EVRPEnv(num_customers=args.nc, num_stations=args.ns,
                          grid_size=args.grid, randomize_world=True, **common)
        return Monitor(env)
    return _init


def build_stages(args, n_total):
    """[(name, (lo, hi), steps), ...]"""
    if not args.curriculum:
        return [("all", (args.min_visit, args.max_visit), args.steps)]

    sizes = [int(x) for x in args.curriculum.split(",")]
    if sorted(sizes) != sizes or sizes[0] < 1:
        sys.exit("--curriculum sizes must be increasing, e.g. 5,15,30")
    if sizes[-1] > n_total:
        sys.exit(f"--curriculum asks for {sizes[-1]} customers but the map only has "
                 f"{n_total}. Use a bigger map (examples/large_map.json) or --nc.")
    if args.stage_steps:
        steps = [int(x) for x in args.stage_steps.split(",")]
        if len(steps) != len(sizes):
            sys.exit("--stage-steps needs one value per curriculum stage")
    else:
        steps = [int(args.steps * s / sum(sizes)) for s in sizes]
    return [(f"stage{i + 1}_{size}",
             (max(1, math.ceil(args.stage_min_frac * size)), size), st)
            for i, (size, st) in enumerate(zip(sizes, steps))]


def make_model(train_env, seed, verbose=1, args=None):
    """MaskablePPO with the hyperparameters every shipped model was trained with.
    With args.station_encoder, the policy is policies.station_encoder."""
    policy, policy_kwargs = "MlpPolicy", dict(net_arch=dict(pi=[256, 256], vf=[256, 256]))
    if args is not None and getattr(args, "station_encoder", False):
        from envs.evrp_env import station_encoder_layout
        from policies.station_encoder import StationEncoderPolicy
        lay = station_encoder_layout(args.lookahead, args.route_horizon, args.max_stations,
                                     getattr(args, "physics_obs", False),
                                     bool(getattr(args, "lambda_range", None)))
        policy = StationEncoderPolicy
        policy_kwargs = dict(global_dim=lay["global_dim"], row_dim=lay["row_dim"],
                             slots=lay["slots"], encoder=args.encoder)
    return MaskablePPO(
        policy,
        train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=verbose,
        seed=seed,
        policy_kwargs=policy_kwargs,
    )


def warm_start(model, train_env, src_dir, sample_env_fn, sample_steps=5000):
    """Copy a smaller-observation model into `model` (net2net-style widening).

    The source observation must be the first n_old values of the new one (true
    for a --no-graph-obs model -> graph_obs model with the same lookahead,
    charge levels and clamp). First-layer weights for the extra inputs are set
    to zero, so the new policy and value function start out identical to the
    source. Observation-normalisation stats are copied for the shared inputs;
    for the extra inputs they are estimated from a short random rollout."""
    import pickle

    import numpy as np
    import torch

    src = MaskablePPO.load(os.path.join(src_dir, "ppo_evrp_final.zip"), device="cpu")
    n_old = src.observation_space.shape[0]
    n_new = model.observation_space.shape[0]
    if src.action_space.n != model.action_space.n or n_old > n_new:
        sys.exit(f"--init-from {src_dir}: incompatible model ({n_old} obs / "
                 f"{src.action_space.n} actions vs {n_new} / {model.action_space.n})")
    old_sd, new_sd = src.policy.state_dict(), model.policy.state_dict()
    for k, v in new_sd.items():
        o = old_sd[k]
        if o.shape == v.shape:
            new_sd[k] = o.clone()
        elif o.dim() == 2 and o.shape[0] == v.shape[0] and o.shape[1] == n_old:
            w = torch.zeros_like(v)
            w[:, :n_old] = o
            new_sd[k] = w
        else:
            sys.exit(f"--init-from: can't map parameter {k} {tuple(o.shape)} -> {tuple(v.shape)}")
    model.policy.load_state_dict(new_sd)

    with open(os.path.join(src_dir, "vec_normalize.pkl"), "rb") as f:
        src_norm = pickle.load(f)
    env = sample_env_fn()
    rng = np.random.default_rng(0)
    obs_list, (obs, _) = [], env.reset()
    for _ in range(sample_steps):
        obs_list.append(obs)
        mask = env.unwrapped.action_masks()
        obs, _, term, trunc, _ = env.step(int(rng.choice(np.flatnonzero(mask))))
        if term or trunc:
            obs, _ = env.reset()
    sample = np.array(obs_list)
    rms = train_env.obs_rms
    rms.mean = np.concatenate([src_norm.obs_rms.mean, sample[:, n_old:].mean(axis=0)])
    rms.var = np.concatenate([src_norm.obs_rms.var, sample[:, n_old:].var(axis=0) + 1e-4])
    rms.count = src_norm.obs_rms.count
    train_env.ret_rms = src_norm.ret_rms
    print(f"Warm start from {src_dir}: {n_old} -> {n_new} observation values "
          f"({n_new - n_old} new inputs start with zero weight)")


def save_config(args, n_stations, stages, path):
    cfg = {**vars(args), "num_stations": n_stations,
           "env_kwargs": env_kwargs(args),
           "stages": [{"name": n, "visit_range": list(r), "steps": s}
                      for n, r, s in stages]}
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Train MaskablePPO on fixed-order EVRP")
    parser.add_argument("--map", type=str, default=None,
                        help="JSON map (fixed known graph). Omit to train on random maps.")
    parser.add_argument("--nc", type=int, default=10, help="Customers per random map")
    parser.add_argument("--ns", type=int, default=6, help="Stations per random map")
    parser.add_argument("--grid", type=float, default=40.0, help="Random map half-size")
    parser.add_argument("--min-visit", type=int, default=None,
                        help="Fewest customers in a sampled visit order (default: half)")
    parser.add_argument("--max-visit", type=int, default=None,
                        help="Most customers in a sampled visit order (default: all)")
    parser.add_argument("--curriculum", type=str, default=None,
                        help="Comma-separated route sizes trained in turn, e.g. 5,15,30")
    parser.add_argument("--stage-steps", type=str, default=None,
                        help="Comma-separated steps per curriculum stage "
                             "(default: --steps split in proportion to stage size)")
    parser.add_argument("--stage-min-frac", type=float, default=0.5,
                        help="Each stage samples routes of ceil(frac*size)..size customers")
    parser.add_argument("--lookahead", type=int, default=4, help="Hours of future prices observed")
    parser.add_argument("--route-horizon", type=int, default=DEFAULT_ROUTE_HORIZON,
                        help="Upcoming legs described one by one in the observation "
                             "(the whole remaining route is always summarised per station)")
    parser.add_argument("--graph-version", type=int, default=2, choices=(1, 2),
                        help="Whole-route station view: 1 = best detour per station, "
                             "2 = cheapest reachable price along the route")
    parser.add_argument("--no-clamp", action="store_true",
                        help="Allow charging beyond the energy the rest of the route "
                             "needs (old behaviour; the extra is wasted at the depot)")
    parser.add_argument("--station-encoder", action="store_true",
                        help="Shared station encoder (policies/station_encoder.py): one model "
                             "for any number/layout of stations up to --max-stations")
    parser.add_argument("--encoder", default="deepsets", choices=("deepsets", "attention"),
                        help="Station encoder variant (attention: stations can compare each other)")
    parser.add_argument("--max-stations", type=int, default=12,
                        help="Station slots of a --station-encoder model")
    parser.add_argument("--station-range", default="3,10",
                        help="Station counts of the random training maps (--station-encoder)")
    parser.add_argument("--map-mix", type=float, default=0.5,
                        help="With --map and --station-encoder: share of envs on random maps "
                             "(the rest use the known map)")
    parser.add_argument("--city", action="store_true",
                        help="Random maps in realistic units: the CITY_PARAMS van (km, h, $), "
                             "customer demands, a city +-12 km across (see utils/world.py)")
    parser.add_argument("--physics-obs", action="store_true",
                        help="Extra inputs for load, charging speed and service time "
                             "(Track 3, v7); needed for the model to see the physics")
    parser.add_argument("--traffic", default="map", choices=("map", "synthetic", "off"),
                        help="Road traffic (Track 4): the map's own network, generated "
                             "multi-day traffic tables, or straight lines")
    parser.add_argument("--traffic-days", type=int, default=4,
                        help="--traffic synthetic: simulated days per map (one per episode)")
    parser.add_argument("--time-cost", type=float, default=0.0,
                        help="Lambda: $ per hour of route time added to the objective")
    parser.add_argument("--lambda-range", default=None,
                        help="'lo,hi': draw lambda per episode and give it to the model as an "
                             "input (one model for the whole cost-time trade-off)")
    parser.add_argument("--tw-slack", default=None,
                        help="Random windows: deadline 'lo,hi' hours after a feasible arrival "
                             "(default 0.5,6; --city: 0.25,1.5)")
    parser.add_argument("--tw-width", default=None,
                        help="Random windows: width 'lo,hi' hours (default 4,16; --city: 1,4)")
    parser.add_argument("--demand-range", default=None,
                        help="Random maps: customer demand (kg) drawn from 'lo,hi'")
    parser.add_argument("--world-params", default=None,
                        help="Random maps: JSON of WORLD_PARAMS overrides, "
                             "e.g. '{\"load_factor\": 0.3, \"taper_soc\": 0.8}'")
    parser.add_argument("--no-graph-obs", action="store_true",
                        help="Old observation: only the next two legs, no map layout or "
                             "whole-route station view")
    parser.add_argument("--charge-levels", type=str,
                        default=",".join(str(l) for l in DEFAULT_CHARGE_LEVELS),
                        help="Target battery fractions a charge can stop at; 0 = just "
                             "enough, must include 1 (full). Use '1' for full-only.")
    parser.add_argument("--tw-prob", type=float, default=0.0,
                        help="Fraction of training routes given random (always "
                             "achievable) customer time windows; 0 = none")
    parser.add_argument("--late-fixed", type=float, default=5.0,
                        help="Penalty ($) for each customer reached late")
    parser.add_argument("--late-per-hour", type=float, default=2.0,
                        help="Extra penalty ($) per hour late")
    parser.add_argument("--steps", type=int, default=500_000, help="Total training steps")
    parser.add_argument("--envs", type=int, default=4, help="Parallel environments")
    parser.add_argument("--subproc", action="store_true",
                        help="Run the parallel environments in separate processes")
    parser.add_argument("--vec", default=None, choices=("dummy", "subproc", "rust"),
                        help="How the training envs run: dummy (one process), subproc "
                             "(one process each, same as --subproc) or rust (all envs "
                             "stepped in one call of the Rust extension; station encoder "
                             "only; same episodes and results as the Python envs)")
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42, help="Base seed")
    parser.add_argument("--save-dir", type=str, default="models/saved_weights")
    parser.add_argument("--init-from", type=str, default=None,
                        help="Warm start from a trained model folder whose observation is "
                             "a prefix of this one (e.g. a --no-graph-obs model): its "
                             "weights are copied, the extra inputs start with zero weight, "
                             "so training begins exactly at that model's behaviour")
    args = parser.parse_args()
    args.charge_levels = [float(x) for x in args.charge_levels.split(",")]
    args.station_range = [int(x) for x in args.station_range.split(",")]
    if args.city and args.grid == 40.0:
        args.grid = CITY_GRID
    if args.physics_obs and args.init_from:
        sys.exit("--init-from can't be combined with --physics-obs (different input size)")
    if args.station_encoder and args.init_from:
        sys.exit("--init-from can't be combined with --station-encoder (different network)")

    base_map = load_world(args.map) if args.map else None
    n_total = base_map.num_customers if base_map else args.nc
    n_stations = base_map.num_stations if base_map else args.ns
    if args.curriculum and base_map is None:
        args.nc = n_total = max(args.nc, max(int(x) for x in args.curriculum.split(",")))
    args.max_visit = min(args.max_visit or n_total, n_total)
    args.min_visit = max(1, min(args.min_visit or max(1, n_total // 2), args.max_visit))
    stages = build_stages(args, n_total)

    os.makedirs(args.save_dir, exist_ok=True)
    cfg_path = os.path.join(args.save_dir, "train_config.json")
    save_config(args, n_stations, stages, cfg_path)
    where = f"map {args.map}" if base_map else f"random maps ({args.nc} customers)"
    print(f"Training MaskablePPO on {where}, {n_stations} stations, "
          f"charge levels {args.charge_levels}, time windows on "
          f"{100 * max(args.tw_prob, 0):.0f}% of routes")
    for name, (lo, hi), st in stages:
        print(f"  {name}: routes of {lo}-{hi} customers, {st} steps")

    vec_mode = args.vec or ("subproc" if args.subproc else "dummy")
    if vec_mode == "rust":
        if not args.station_encoder:
            sys.exit("--vec rust needs --station-encoder")
        from envs.rust_vec_env import RustVecEnv
        vec_cls = RustVecEnv
    else:
        vec_cls = SubprocVecEnv if vec_mode == "subproc" else DummyVecEnv
    # station encoder: features are already in [0, 1]; per-slot normalisation
    # would make the model depend on station order, so it is switched off
    norm_obs = not args.station_encoder
    n_random = round(args.envs * args.map_mix) if args.station_encoder else 0
    if args.station_encoder and base_map is None:
        n_random = args.envs
    train_env = VecNormalize(
        vec_cls([make_env(args, base_map, args.seed + i, stages[0][1],
                          random_map=i < n_random)
                 for i in range(args.envs)]),
        norm_obs=norm_obs, norm_reward=True, clip_obs=10.0,
    )

    if args.station_encoder:
        print(f"Station encoder ({args.encoder}, {args.max_stations} slots): {n_random} of "
              f"{args.envs} envs on random maps with {args.station_range[0]}-"
              f"{args.station_range[1]} stations")
    model = make_model(train_env, args.seed, args=args)
    if args.init_from:
        lo = min(r[0] for _, r, _ in stages)
        hi = max(r[1] for _, r, _ in stages)
        warm_start(model, train_env, args.init_from,
                   make_env(args, base_map, args.seed + 10_000, (lo, hi)))

    # Fixed eval episodes, disjoint from training and test seeds.
    eval_pool = list(range(EVAL_SEED_START, EVAL_SEED_START + args.eval_episodes))
    freq = max(10_000 // args.envs, 1)
    multi = len(stages) > 1

    for i, (name, vrange, st) in enumerate(stages):
        if st <= 0:
            continue
        stage_dir = os.path.join(args.save_dir, name) if multi else args.save_dir
        os.makedirs(stage_dir, exist_ok=True)
        train_env.env_method("set_visit_range", vrange)

        eval_env = VecNormalize(
            DummyVecEnv([make_env(args, base_map, 0, vrange, world_seed_pool=eval_pool,
                                  random_map=base_map is None and args.station_encoder)]),
            norm_obs=norm_obs, norm_reward=False, clip_obs=10.0, training=False,
        )
        if norm_obs:
            eval_env.obs_rms = train_env.obs_rms   # share running observation stats

        callbacks = [
            CheckpointCallback(save_freq=freq, save_path=args.save_dir,
                               name_prefix="ppo_evrp", save_vecnormalize=True),
            MaskableEvalCallback(eval_env, best_model_save_path=stage_dir,
                                 log_path=stage_dir, eval_freq=freq,
                                 n_eval_episodes=len(eval_pool), deterministic=True),
        ]
        print(f"\n=== {name}: routes of {vrange[0]}-{vrange[1]} customers, {st} steps ===")
        model.learn(total_timesteps=st, callback=callbacks, progress_bar=True,
                    reset_num_timesteps=(i == 0))
        if multi:
            model.save(os.path.join(stage_dir, "model"))
            train_env.save(os.path.join(stage_dir, "vec_normalize.pkl"))

    final_path = os.path.join(args.save_dir, "ppo_evrp_final")
    model.save(final_path)
    train_env.save(os.path.join(args.save_dir, "vec_normalize.pkl"))
    if multi:
        # best checkpoint of the last (longest-route) stage
        last_dir = os.path.join(args.save_dir, stages[-1][0])
        for f in ("best_model.zip", "evaluations.npz"):
            if os.path.exists(os.path.join(last_dir, f)):
                shutil.copy(os.path.join(last_dir, f), os.path.join(args.save_dir, f))
    save_config(args, n_stations, stages, cfg_path)
    print(f"\nTraining complete. Model saved to {final_path}.zip")


if __name__ == "__main__":
    main()
