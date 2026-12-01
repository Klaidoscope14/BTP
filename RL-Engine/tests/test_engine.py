"""
Sanity tests for the RL engine (no training needed):

    python -m pytest tests -q
"""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from envs.evrp_env import EVRPEnv  # noqa: E402
from evaluate import BASELINES, make_optimal_policy, run_episode  # noqa: E402
from utils.optimal_solver import solve_optimal  # noqa: E402
from utils.world import load_world, world_from_dict, world_to_dict  # noqa: E402

MAP = load_world(os.path.join(ROOT, "examples", "sample_map.json"))


def make(ep, k=(4, 10), **kw):
    return EVRPEnv(fixed_world=MAP, randomize_order=True, visit_range=k,
                   world_seed_pool=[1000 + ep], **kw)


def brute_force(env):
    """Cheapest completion over every action the mask could allow."""
    best = [float("inf")]
    n = len(env.mandatory_sequence)

    def rec(node, b, t, leg, c):
        if leg >= n:
            best[0] = min(best[0], c)
            return
        for _, r in env.valid_legs(node, b, t, leg):
            rec(r.target, r.battery, r.time, leg + 1, c + r.objective)

    rec(env.current_node_idx, env.battery, env.time, 0, 0.0)
    return best[0]


@pytest.mark.parametrize("tw", ["off", "random"])
def test_masked_random_play_never_dies(tw):
    rng = np.random.default_rng(0)
    for ep in range(100):
        env = make(ep, (4, 15), time_windows=tw)
        env.reset()
        done = False
        while not done:
            obs, _, done, _, info = env.step(rng.choice(np.flatnonzero(env.action_masks())))
            assert env.observation_space.contains(obs)
        assert not info.get("dead")


def test_partial_charging_actions():
    env = make(0)
    assert env.action_space.n == 1 + MAP.num_stations * len(env.charge_levels)
    for a in range(1, env.action_space.n):
        s, l = env.decode(a)
        assert env.encode(s, l) == a


BACKENDS = ["python"] + (["rust"] if __import__("utils.optimal_solver", fromlist=["x"])
                         .rust_available() else [])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("levels,tw", [((0, 0.25, 0.5, 0.75, 1.0), "off"),
                                       ((1.0,), "off"),
                                       ((0, 0.25, 0.5, 0.75, 1.0), "random")])
def test_solver_matches_brute_force(levels, tw, backend):
    for ep in range(10):
        env = make(ep, (2, 3), charge_levels=levels, time_windows=tw)
        res = solve_optimal(env, backend=backend)
        assert res.proven
        assert res.cost == pytest.approx(brute_force(env), abs=1e-6)
        info = {}
        for a in res.actions:                     # the plan replays in the env
            _, _, _, _, info = env.step(a)
        assert info["objective"] == pytest.approx(res.cost, abs=1e-6)


def test_optimal_beats_every_baseline():
    opt = make_optimal_policy(30)
    for ep in range(10):
        best = run_episode(make(ep, time_windows="random"), opt)["objective"]
        for policy in BASELINES.values():
            info = run_episode(make(ep, time_windows="random"), policy)
            assert info["objective"] >= best - 1e-6


def test_partial_charging_never_worse_than_full_only():
    for ep in range(10):
        part = solve_optimal(make(ep, (4, 8))).cost
        full = solve_optimal(make(ep, (4, 8), charge_levels=(1.0,))).cost
        assert part <= full + 1e-6


def test_random_windows_are_achievable():
    # with lateness made prohibitively expensive, the optimum is never late
    # (with the default $5 penalty being a little late can be the cheaper plan)
    for ep in range(20):
        env = make(ep, (4, 10), time_windows="random", late_penalty_fixed=1e4)
        info = run_episode(env, make_optimal_policy(30))
        assert info["late_stops"] == 0


def test_windows_json_roundtrip():
    path = os.path.join(ROOT, "examples", "sample_map_tw.json")
    w = load_world(path)
    assert w.has_windows
    w2 = world_from_dict(world_to_dict(w))
    assert np.allclose(w.windows, w2.windows)


def test_set_visit_range():
    env = EVRPEnv(fixed_world=load_world(os.path.join(ROOT, "examples", "large_map.json")),
                  randomize_order=True, visit_range=(3, 5), seed=0)
    env.set_visit_range((25, 30))
    for _ in range(5):
        env.reset()
        assert 25 <= len(env.world.visit_order) <= 30


def test_depot_return_is_the_last_leg():
    for ep in range(10):
        env = make(ep)
        env.reset()
        assert env.mandatory_sequence[-1] == MAP.depot.index
        steps, done = 0, False
        while not done:
            _, _, done, _, info = env.step(_first_mask(env))
            steps += 1
        assert steps == len(env.world.visit_order) + 1
        assert env.current_node_idx == MAP.depot.index
        assert env.path[-1] == MAP.depot.index


def _first_mask(env):
    return int(np.flatnonzero(env.action_masks())[0])


def test_graph_obs_size():
    M, K, H = MAP.num_stations, 4, 5
    assert make(0).obs_dim == 11 + 5 * M + M * K + 2 + 2 * M + 2 * H + 4 * M + 4     # v5 default
    assert make(0, graph_version=1).obs_dim == 11 + 5 * M + M * K + 2 + 2 * M + 2 * H + 4 * M
    assert make(0, route_horizon=3).obs_dim == 11 + 5 * M + M * K + 2 + 2 * M + 6 + 4 * M + 4
    assert make(0, graph_obs=False).obs_dim == 11 + 5 * M + M * K      # old layout


def test_graph_features_see_the_whole_route():
    """best_detour per station == brute-force minimum over every remaining leg
    (the return to the depot included)."""
    M = MAP.num_stations
    rng = np.random.default_rng(1)
    for ep in range(20):
        env = make(ep, (4, 15), graph_version=1)
        env.reset()
        w = env.world
        seq = env.mandatory_sequence
        max_dist = float(w.distance_matrix.max()) + 1e-6
        off = 11 + 5 * M + M * env.price_lookahead + 2 + 2 * M + 2 * env.route_horizon
        done = False
        while not done:
            obs = env._get_obs()
            j0 = env.leg_index
            for s in range(M):
                sg = w.station_global_index(s)
                want = min(w.dist(a, sg) + w.dist(sg, b) - w.dist(a, b)
                           for a, b in zip([env.current_node_idx] + seq[j0:-1],
                                           seq[j0:]))
                assert obs[off + s] == pytest.approx(min(1.0, max(0.0, want) / max_dist),
                                                     abs=1e-5)
            _, _, done, _, _ = env.step(rng.choice(np.flatnonzero(env.action_masks())))


def test_old_configs_keep_the_old_observation():
    from envs.evrp_env import env_kwargs_from_config
    ek = env_kwargs_from_config({"env_kwargs": {"price_lookahead": 4}})
    assert ek["graph_obs"] is False
    assert EVRPEnv(fixed_world=MAP, **ek).obs_dim == 65
    assert "graph_obs" not in env_kwargs_from_config({})   # no model: env default


def test_clamp_never_buys_unusable_energy():
    """With clamp_to_finish a charge never leaves the station with more than
    the direct drive to the end of the route needs (or the minimum safe level)."""
    rng = np.random.default_rng(2)
    for ep in range(30):
        env = make(ep, (4, 15), graph_version=2)
        env.reset()
        w, done = env.world, False
        while not done:
            for a, r in env.valid_legs(env.current_node_idx, env.battery, env.time,
                                       env.leg_index):
                if r.station is None:
                    continue
                finish = w.energy_for_dist(env.station_to_end[env.leg_index, r.station])
                enough = env.charge_target(r.station, 0, env.leg_index)
                left_station = r.battery + w.energy_for_dist(
                    w.dist(w.station_global_index(r.station), r.target))
                assert left_station <= max(finish, enough) + 1e-6
            _, _, done, _, _ = env.step(rng.choice(np.flatnonzero(env.action_masks())))


def test_clamp_never_raises_the_optimum():
    for ep in range(10):
        clamped = solve_optimal(make(ep, (4, 8), clamp_to_finish=True)).cost
        loose = solve_optimal(make(ep, (4, 8), clamp_to_finish=False)).cost
        assert clamped <= loose + 1e-6


def test_old_configs_keep_old_charging():
    from envs.evrp_env import env_kwargs_from_config
    assert env_kwargs_from_config({"env_kwargs": {}})["clamp_to_finish"] is False
    v3 = env_kwargs_from_config({"env_kwargs": {"graph_obs": True}})
    assert v3["graph_version"] == 1 and v3["clamp_to_finish"] is False


def test_warm_start_starts_exactly_at_the_source_model(tmp_path):
    """--init-from: a short-observation model copied into a whole-graph model
    picks the same action on every state before any training."""
    import pickle
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from train import warm_start

    small_env = lambda: make(0, graph_obs=False)
    big_env = lambda: make(0)
    src = MaskablePPO("MlpPolicy", DummyVecEnv([small_env]), seed=0, n_steps=64,
                      policy_kwargs=dict(net_arch=[32]))
    src.save(tmp_path / "ppo_evrp_final.zip")
    src_norm = VecNormalize(DummyVecEnv([small_env]))
    with open(tmp_path / "vec_normalize.pkl", "wb") as f:
        pickle.dump(src_norm, f)

    venv = VecNormalize(DummyVecEnv([big_env]))
    dst = MaskablePPO("MlpPolicy", venv, seed=1, n_steps=64, policy_kwargs=dict(net_arch=[32]))
    warm_start(dst, venv, str(tmp_path), big_env, sample_steps=200)

    rng = np.random.default_rng(0)
    for ep in range(5):
        env = make(ep, (4, 12))
        env.reset()
        done = False
        while not done:
            big = env._get_obs()
            small = big[:src.observation_space.shape[0]]
            mask = env.action_masks()
            a_src, _ = src.predict(src_norm.normalize_obs(small), action_masks=mask, deterministic=True)
            a_dst, _ = dst.predict(venv.normalize_obs(big), action_masks=mask, deterministic=True)
            assert int(a_src) == int(a_dst)
            _, _, done, _, _ = env.step(rng.choice(np.flatnonzero(mask)))


def test_parallel_benchmark_equals_serial():
    import evaluate
    args = evaluate.parse_args(["--map", os.path.join(ROOT, "examples", "sample_map.json"),
                                "--random-orders", "--min-visit", "4", "--max-visit", "8",
                                "--episodes", "6", "--tw-prob", "0.5", "--optimal",
                                "--jobs", "3"])
    env_factory, methods, _ = evaluate.build_setup(args, quiet=True)
    serial = evaluate.run_episodes(env_factory, methods, 6, jobs=1)
    parallel = evaluate.run_episodes(env_factory, methods, 6, jobs=3, args=args)
    for s, p in zip(serial, parallel):
        assert s.keys() == p.keys()
        for name in s:
            assert s[name]["objective"] == pytest.approx(p[name]["objective"], abs=1e-9)
            assert s[name]["num_charges"] == p[name]["num_charges"]


def _rust_vs_python(env):
    py = solve_optimal(env, backend="python")
    rs = solve_optimal(env, backend="rust")
    assert py.proven and rs.proven
    assert rs.cost == pytest.approx(py.cost, abs=1e-6)
    assert rs.nodes == py.nodes                     # same search, step for step
    so_far = env.total_distance_cost + env.total_charge_cost + env.total_penalty
    info = {}
    for a in rs.actions:                            # Rust's plan replays in the Python env
        _, _, _, _, info = env.step(a)
    assert info["objective"] - so_far == pytest.approx(rs.cost, abs=1e-6)


@pytest.mark.skipif("rust" not in BACKENDS, reason="rust/evrp_core not built")
@pytest.mark.parametrize("kw", [dict(),                                    # v5 defaults
                                dict(time_windows="random"),
                                dict(clamp_to_finish=False),
                                dict(charge_levels=(1.0,)),
                                dict(clamp_to_finish=False, time_windows="random",
                                     late_penalty_fixed=0.5, late_penalty_per_hour=0.1)])
def test_rust_solver_equals_python(kw):
    for ep in range(25):
        _rust_vs_python(make(ep, (3, 11), **kw))


@pytest.mark.skipif("rust" not in BACKENDS, reason="rust/evrp_core not built")
def test_rust_solver_random_maps_and_mid_route():
    rng = np.random.default_rng(3)
    for ep in range(20):
        env = EVRPEnv(num_customers=12, num_stations=5, num_visit=int(rng.integers(3, 10)),
                      world_seed_pool=[5000 + ep], time_windows="random", tw_prob=0.5)
        for _ in range(int(rng.integers(0, 3))):       # start part-way along the route
            if env.leg_index < len(env.mandatory_sequence) - 1:
                env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
        _rust_vs_python(env)


# ── Track 2: station slots and the per-station observation ──────────────────
def enc(ep=0, k=(4, 12), world=None, **kw):
    kw.setdefault("max_stations", 12)
    if world is None and "station_range" not in kw:
        world = MAP
    if world is not None:
        return EVRPEnv(fixed_world=world, randomize_order=True, visit_range=k,
                       world_seed_pool=[1000 + ep], station_encoder=True, **kw)
    return EVRPEnv(num_customers=30, visit_range=k, world_seed_pool=[1000 + ep],
                   station_encoder=True, **kw)


def _rows(env, obs):
    L = env.layout
    return obs[L["global_dim"]:].reshape(L["slots"], L["row_dim"])


def test_encoder_layout_and_padding():
    from envs.evrp_env import station_encoder_layout
    env = enc()
    L = station_encoder_layout(4, 5, 12)
    assert env.obs_dim == L["obs_dim"] == L["global_dim"] + 12 * L["row_dim"]
    assert env.action_space.n == 1 + 12 * len(env.charge_levels)
    obs = env.reset()[0]
    rows = _rows(env, obs)
    M = MAP.num_stations
    assert (rows[:M, -1] == 1).all() and (rows[M:] == 0).all()      # present flag / padding
    assert env.observation_space.contains(obs)
    assert not env.action_masks()[1 + M * len(env.charge_levels):].any()


def test_encoder_rows_match_the_classic_observation():
    """Each row holds the same numbers the classic (graph_version=2) observation
    has for that station."""
    M, K = MAP.num_stations, 4
    a, b = make(3), enc(3)
    oa, ob = a.reset()[0], b.reset()[0]
    rows = _rows(b, ob)
    np.testing.assert_allclose(rows[:M, 0], oa[11:11 + M], atol=1e-6)               # price now
    np.testing.assert_allclose(rows[:M, 1], oa[11 + M:11 + 2 * M], atol=1e-6)        # at arrival
    np.testing.assert_allclose(rows[:M, 2:2 + K], oa[11 + 2 * M:11 + 2 * M + M * K]
                               .reshape(M, K), atol=1e-6)                           # next hours
    np.testing.assert_allclose(ob[:11], oa[:11], atol=1e-6)                          # base globals


@pytest.mark.parametrize("tw", ["off", "random"])
def test_varying_station_counts_never_die(tw):
    rng = np.random.default_rng(4)
    seen = set()
    for ep in range(40):
        env = enc(ep, (4, 20), station_range=(3, 10), time_windows=tw)
        env.reset()
        M = env.world.num_stations
        seen.add(M)
        done = False
        while not done:
            mask = env.action_masks()
            assert not mask[1 + M * env.num_levels:].any()          # padded slots never allowed
            obs, _, done, _, info = env.step(rng.choice(np.flatnonzero(mask)))
            assert env.observation_space.contains(obs)
        assert not info.get("dead")
    assert len(seen) >= 5                                            # really varies


def test_permuting_stations_permutes_the_observation():
    from utils.world import permute_stations
    order = [3, 0, 5, 1, 4, 2]
    W2 = permute_stations(MAP, order)
    for ep in range(5):
        a, b = enc(ep), enc(ep, world=W2)
        oa, ob = a.reset()[0], b.reset()[0]
        done = False
        rng = np.random.default_rng(ep)
        while not done:
            ra, rb = _rows(a, oa), _rows(b, ob)
            np.testing.assert_allclose(ob[:a.layout["global_dim"]], oa[:a.layout["global_dim"]],
                                       atol=1e-6)
            np.testing.assert_allclose(rb[:6], ra[order], atol=1e-6)
            ma, mb = a.station_mask(), b.station_mask()
            assert (mb == ma[order]).all()
            act = int(rng.choice(np.flatnonzero(a.action_masks())))
            st, lv = a.decode(act)
            act_b = act if st is None else b.encode(order.index(st), lv)
            oa, _, done, _, _ = a.step(act)
            ob, _, _, _, _ = b.step(act_b)


def test_baselines_and_solvers_on_padded_envs():
    for ep in range(8):
        for kw in (dict(), dict(station_range=(3, 10), time_windows="random")):
            env = enc(ep, (3, 9), **kw)
            for policy in BASELINES.values():
                assert not run_episode(enc(ep, (3, 9), **kw), policy).get("dead")
            if "rust" in BACKENDS:
                _rust_vs_python(env)


def _encoder_model(encoder, seed=0):
    from types import SimpleNamespace
    from stable_baselines3.common.vec_env import DummyVecEnv
    from train import make_model
    args = SimpleNamespace(station_encoder=True, lookahead=4, route_horizon=5,
                           max_stations=12, encoder=encoder)
    return make_model(DummyVecEnv([lambda: enc(0)]), seed=seed, verbose=0, args=args)


@pytest.mark.parametrize("encoder", ["deepsets", "attention"])
def test_station_encoder_policy_ignores_station_order(encoder):
    """Permuting the map's stations permutes the station action probabilities
    the same way and leaves 'go direct' and the value unchanged."""
    import torch
    from utils.world import permute_stations
    model = _encoder_model(encoder)
    L = 5
    order = [4, 2, 0, 5, 1, 3]
    W2 = permute_stations(MAP, order)
    for ep in range(6):
        a, b = enc(ep), enc(ep, world=W2)
        oa, ob = a.reset()[0], b.reset()[0]
        with torch.no_grad():
            da = model.policy.get_distribution(torch.as_tensor(oa[None]),
                                               action_masks=a.action_masks()[None])
            db = model.policy.get_distribution(torch.as_tensor(ob[None]),
                                               action_masks=b.action_masks()[None])
            va = model.policy.predict_values(torch.as_tensor(oa[None])).item()
            vb = model.policy.predict_values(torch.as_tensor(ob[None])).item()
        pa = da.distribution.probs[0].numpy()
        pb = db.distribution.probs[0].numpy()
        assert pb[0] == pytest.approx(pa[0], abs=1e-5)
        for s_b, s_a in enumerate(order):
            np.testing.assert_allclose(pb[1 + s_b * L:1 + (s_b + 1) * L],
                                       pa[1 + s_a * L:1 + (s_a + 1) * L], atol=1e-5)
        assert vb == pytest.approx(va, abs=1e-4)
        assert pa[1 + 6 * L:].sum() == 0                           # padded slots never chosen


def test_station_encoder_save_load_roundtrip(tmp_path):
    from sb3_contrib import MaskablePPO
    model = _encoder_model("attention", seed=3)
    model.save(tmp_path / "m.zip")
    loaded = MaskablePPO.load(tmp_path / "m.zip", device="cpu")
    for ep in range(3):
        env = enc(ep, station_range=(3, 10), world=None)
        obs = env.reset()[0]
        done = False
        while not done:
            m = env.action_masks()
            a1, _ = model.predict(obs, action_masks=m, deterministic=True)
            a2, _ = loaded.predict(obs, action_masks=m, deterministic=True)
            assert int(a1) == int(a2)
            obs, _, done, _, _ = env.step(int(a1))
