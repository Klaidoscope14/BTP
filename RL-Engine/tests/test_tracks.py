"""Tests for the later tracks: one-day windows and units (Track 3), road
traffic and the cost of time (Track 4), the SUMO table builder (Track 4
phase 4) and the density benchmark (Track 5)."""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from envs.evrp_env import EVRPEnv, station_encoder_layout  # noqa: E402
from evaluate import BASELINES, make_optimal_policy, run_episode  # noqa: E402
from utils.optimal_solver import rust_available, solve_optimal  # noqa: E402
from utils.traffic import RoadNetwork, synthetic_network  # noqa: E402
from utils.world import (CITY_WINDOWS, load_world, with_day, with_network,  # noqa: E402
                         without_network, world_from_dict, world_to_dict)

MAP = load_world(os.path.join(ROOT, "examples", "sample_map.json"))
CITY = load_world(os.path.join(ROOT, "examples", "city_large_map.json"))
BACKENDS = ["python"] + (["rust"] if rust_available() else [])


def brute_force(env):
    best = [float("inf")]
    n = len(env.mandatory_sequence)

    def rec(node, b, t, leg, c):
        if leg >= n:
            best[0] = min(best[0], c)
            return
        for _, r in env.valid_legs(node, b, t, leg):
            rec(r.target, r.battery, r.time, leg + 1, c + r.objective)

    rec(env.current_node_idx, env.battery, env.time, env.leg_index, 0.0)
    return best[0]


def tenv(ep, k=(4, 10), world=MAP, **kw):
    kw.setdefault("traffic", "synthetic")
    return EVRPEnv(fixed_world=world, randomize_order=True, visit_range=k,
                   world_seed_pool=[2000 + ep], **kw)


# ── Track 4: the road network tables ────────────────────────────────────────
def test_fifo_and_midnight_continuity():
    net = synthetic_network(MAP, days=3, seed=1)
    rng = np.random.default_rng(0)
    ts = np.arange(0.0, 48.0, 0.01)
    for _ in range(40):
        a, b = rng.choice(MAP.num_nodes, 2, replace=False)
        for d in range(net.days):
            n = net.with_day(d)
            arr = np.array([t + n.travel_time(a, b, t) for t in ts])
            assert (np.diff(arr) >= -1e-9).all()               # leaving later never arrives earlier
            assert abs(n.travel_time(a, b, 23.9999) - n.travel_time(a, b, 24.0)) < 1e-3
    assert net.travel_time(3, 3, 8.0) == 0.0 and net.energy_factor(3, 3, 8.0) == 1.0


def test_rush_hour_is_slower_than_night():
    # city scale: legs of minutes (on the abstract maps a leg lasts ~60 h, so
    # FIFO correctly flattens the daily profile)
    net = synthetic_network(CITY, days=4, seed=2)
    for d in range(net.days):
        n = net.with_day(d)
        night = np.mean([n.travel_time(0, j, 3.0) for j in range(1, CITY.num_nodes)])
        rush = np.mean([n.travel_time(0, j, 9.0) for j in range(1, CITY.num_nodes)])
        assert rush > 1.3 * night


def test_network_save_load_and_map_roundtrip(tmp_path):
    net = synthetic_network(MAP, days=2, seed=3)
    path = str(tmp_path / "net.npz")
    net.save(path)
    back = RoadNetwork.load(path)
    assert np.allclose(back.tt, net.tt) and np.allclose(back.ef, net.ef)
    spec = world_to_dict(MAP)
    spec["network"] = "net.npz"
    w = world_from_dict(spec, base_dir=str(tmp_path))
    assert w.network is not None and w.dist(0, 1) >= MAP.dist(0, 1)
    plain = without_network(w)
    assert plain.network is None and plain.dist(0, 1) == MAP.dist(0, 1)
    assert with_day(w, 1).network.day == 1


@pytest.mark.parametrize("tw", ["off", "random"])
def test_traffic_masked_play_never_dies(tw):
    rng = np.random.default_rng(1)
    for ep in range(30):
        for world in (MAP, CITY):
            env = tenv(ep, (4, 12) if world is MAP else (10, 20), world=world,
                       time_windows=tw, lambda_range=(0, 20), lambda_obs=True)
            obs, _ = env.reset()
            assert env.world.network is not None and env.time_cost >= 0
            done = False
            while not done:
                obs, _, done, _, info = env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
                assert env.observation_space.contains(obs)
            assert not info.get("dead")


def test_return_equals_50_minus_objective_with_time_cost():
    for ep in range(10):
        env = tenv(ep, time_cost_per_hour=8.0)
        env.reset()
        total, done = 0.0, False
        while not done:
            _, r, done, _, info = env.step(int(np.flatnonzero(env.action_masks())[0]))
            total += r
        assert total == pytest.approx(50.0 - info["objective"], abs=1e-9)
        assert info["time_cost"] == pytest.approx(8.0 * info["route_hours"], rel=1e-9)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kw", [dict(), dict(time_cost_per_hour=10.0),
                                dict(time_cost_per_hour=5.0, time_windows="random")])
def test_traffic_solver_matches_brute_force(kw, backend):
    for ep in range(8):
        env = tenv(ep, (2, 3), **kw)
        res = solve_optimal(env, backend=backend)
        assert res.proven
        assert res.cost == pytest.approx(brute_force(env), abs=1e-6)
        info = {}
        for a in res.actions:
            _, _, _, _, info = env.step(a)
        assert info["objective"] == pytest.approx(res.cost, abs=1e-6)


def test_time_cost_without_traffic_matches_brute_force():
    for ep in range(8):
        env = tenv(ep, (2, 3), traffic="off", time_cost_per_hour=12.0)
        res = solve_optimal(env, backend="python")
        assert res.cost == pytest.approx(brute_force(env), abs=1e-6)


@pytest.mark.skipif("rust" not in BACKENDS, reason="rust/evrp_core not built")
@pytest.mark.parametrize("kw", [dict(), dict(time_cost_per_hour=10.0, time_windows="random"),
                                dict(traffic="off", time_cost_per_hour=6.0)])
def test_traffic_rust_equals_python(kw):
    rng = np.random.default_rng(5)
    for ep in range(12):
        for world, k in ((MAP, (3, 9)), (CITY, (8, 14))):
            env = tenv(ep, k, world=world, **kw)
            env.reset()
            for _ in range(int(rng.integers(0, 3))):
                if env.leg_index < len(env.mandatory_sequence) - 1:
                    env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
            # generous limit: one of these took > 60 s on a slower cloud core (run 7)
            py = solve_optimal(env, backend="python", time_limit=900)
            rs = solve_optimal(env, backend="rust", time_limit=900)
            assert py.proven and rs.proven
            assert rs.cost == pytest.approx(py.cost, abs=1e-6)
            assert rs.nodes == py.nodes


@pytest.mark.skipif("rust" not in BACKENDS, reason="rust/evrp_core not built")
@pytest.mark.parametrize("kw", [dict(), dict(time_cost_per_hour=10.0, time_windows="random"),
                                dict(traffic="off", time_cost_per_hour=6.0),
                                dict(traffic="off", time_windows="random")])
def test_parallel_solver_same_optimum(kw):
    """The multi-threaded Rust search proves the same optimum as the serial
    one (and its plan really costs that), from the start or mid-route, also
    when started from an incumbent."""
    from utils.optimal_solver import plan_cost
    rng = np.random.default_rng(9)
    for ep in range(10):
        for world, k in ((MAP, (4, 10)), (CITY, (10, 16))):
            env = tenv(ep, k, world=world, **kw)
            env.reset()
            for _ in range(int(rng.integers(0, 3))):
                if env.leg_index < len(env.mandatory_sequence) - 1:
                    env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
            ser = solve_optimal(env, backend="rust", time_limit=300)
            assert ser.proven
            for threads in (2, 8):
                par = solve_optimal(env, backend="rust", time_limit=300, threads=threads)
                assert par.proven
                assert par.cost == pytest.approx(ser.cost, abs=1e-6)
                assert plan_cost(env, par.actions) == pytest.approx(par.cost, abs=1e-6)
            inc = solve_optimal(env, backend="rust", threads=4,
                                incumbent=(ser.cost + 5.0, ser.actions))
            assert inc.cost == pytest.approx(ser.cost, abs=1e-6)


def test_optimal_beats_baselines_under_traffic():
    opt = make_optimal_policy(30)
    for ep in range(6):
        best = run_episode(tenv(ep, time_cost_per_hour=5.0), opt)["objective"]
        for policy in BASELINES.values():
            assert run_episode(tenv(ep, time_cost_per_hour=5.0), policy)["objective"] >= best - 1e-6


def test_lambda_input_layout():
    plain = tenv(0)
    lam = tenv(0, lambda_range=(0, 20), lambda_obs=True)
    assert lam.obs_dim == plain.obs_dim + 1
    L0 = station_encoder_layout(4, 5, 12, physics=True)
    L1 = station_encoder_layout(4, 5, 12, physics=True, lambda_obs=True)
    assert L1["global_dim"] == L0["global_dim"] + 1
    e = tenv(0, world=CITY, k=(10, 15), station_encoder=True, max_stations=12, physics_obs=True,
             lambda_range=(0, 20), lambda_obs=True)
    obs, _ = e.reset()
    assert obs.shape[0] == e.layout["obs_dim"]
    assert obs[e.layout["global_dim"] - 1] == pytest.approx(e.time_cost / (e.time_cost + 10.0), abs=1e-6)


# ── Track 3 additions: one-day windows and the unit label ───────────────────
def test_city_windows_are_one_day_slots_and_achievable():
    for ep in range(12):
        env = EVRPEnv(fixed_world=CITY, randomize_order=True, visit_range=(10, 15),
                      world_seed_pool=[ep], time_windows="random", tw_obs_scale=2.0,
                      late_penalty_fixed=1e4, **{k: tuple(v) for k, v in CITY_WINDOWS.items()})
        env.reset()
        widths = [l - e for e, l in zip(env.tw_earliest, env.tw_latest) if np.isfinite(l)]
        assert widths and max(widths) <= 4.0 + 1e-9
        info = run_episode(env, make_optimal_policy(30))
        assert info["late_stops"] == 0


def test_route_log_uses_the_map_unit():
    env = EVRPEnv(fixed_world=CITY, world_seed_pool=[0])
    env.reset()
    env.step(int(np.flatnonzero(env.action_masks())[0]))
    assert "km" in env.log[-1]


# ── Track 4 phase 4: SUMO outputs -> tables ─────────────────────────────────
def _tiny_sumo(tmp_path):
    """A 4x4 grid road network and two days of edgeData, in SUMO's formats."""
    js, es = [], []
    for i in range(4):
        for j in range(4):
            js.append(f'<junction id="j{i}{j}" type="priority" x="{i * 2000}" y="{j * 2000}"/>')
    for i in range(4):
        for j in range(4):
            for di, dj in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                a, b = i + di, j + dj
                if 0 <= a < 4 and 0 <= b < 4:
                    es.append(f'<edge id="e{i}{j}_{a}{b}" from="j{i}{j}" to="j{a}{b}">'
                              f'<lane id="e{i}{j}_{a}{b}_0" speed="13.9" length="2000"/></edge>')
    net = tmp_path / "tiny.net.xml"
    net.write_text("<net>" + "".join(js + es) + "</net>")
    days = []
    for d in range(2):
        iv = []
        for s in range(96):
            slow = 4.0 if 32 <= s < 44 else 12.0           # 08:00-11:00 rush
            iv.append(f'<interval begin="{s * 900}" end="{(s + 1) * 900}">' + "".join(
                f'<edge id="e{i}{j}_{a}{b}" speed="{slow + d}"/>'
                for i in range(4) for j in range(4)
                for di, dj in ((1, 0), (0, 1)) for a, b in [(i + di, j + dj)]
                if a < 4 and b < 4) + "</interval>")
        p = tmp_path / f"day{d}.edgedata.xml"
        p.write_text("<meandata>" + "".join(iv) + "</meandata>")
        days.append(str(p))
    return str(net), days


def test_build_tables_from_sumo_outputs(tmp_path):
    from traffic.build_tables import main
    net, days = _tiny_sumo(tmp_path)
    out = str(tmp_path / "city")
    main(["--net", net, "--days", *days, "--customers", "6", "--stations", "3",
          "--visit", "4", "--out", out])
    w = load_world(out + ".json")
    assert w.network is not None and w.network.days == 2 and w.unit == "km"
    i, j = 1, 2
    if w.dist(i, j) > 0:
        assert w.network.with_day(0).travel_time(i, j, 9.5) >= w.network.with_day(0).travel_time(i, j, 3.0)
    env = EVRPEnv(fixed_world=w, world_seed_pool=[0], traffic="map")
    env.reset()
    done = False
    while not done:
        _, _, done, _, info = env.step(int(np.flatnonzero(env.action_masks())[0]))
    assert not info.get("dead")


def test_build_tables_parallel_and_station_file(tmp_path):
    """--jobs gives the same tables as one process; a long station file is
    cut to --stations well-spread stations with unique names."""
    import json as _json
    from traffic.build_tables import main
    net, days = _tiny_sumo(tmp_path)
    sf = tmp_path / "stations.json"
    sf.write_text(_json.dumps([{"name": "Tata Power", "x": 2000 * (k % 4), "y": 2000 * (k // 4)}
                               for k in range(10)]))
    outs = []
    for jobs in (1, 2):
        out = str(tmp_path / f"city{jobs}")
        main(["--net", net, "--days", *days, "--customers", "4", "--stations", "3",
              "--stations-file", str(sf), "--visit", "3", "--out", out, "--jobs", str(jobs)])
        outs.append(out)
    a, b = (np.load(o + ".npz", allow_pickle=True) for o in outs)
    assert np.array_equal(a["tt"], b["tt"]) and np.array_equal(a["ef"], b["ef"])
    w = load_world(outs[0] + ".json")
    names = [s.name for s in w.stations]
    assert len(names) == 3 and len(set(names)) == 3


# ── speed work: Rust mask, vectorised travel times, solver incumbent ───────
def _speed_env(backend, traffic, seed):
    from utils.world import CITY_GRID, CITY_TW_OBS_SCALE, random_map_physics
    kw = dict(lambda_range=(0, 20), lambda_obs=True) if traffic == "synthetic" else {}
    return EVRPEnv(num_customers=30, grid_size=CITY_GRID, randomize_world=True,
                   station_range=(3, 8), station_encoder=True, max_stations=12, physics_obs=True,
                   time_windows="random", tw_prob=0.7, tw_obs_scale=CITY_TW_OBS_SCALE,
                   visit_range=(10, 20), traffic=traffic, mask_backend=backend, seed=seed,
                   **{k: list(v) for k, v in CITY_WINDOWS.items()}, **random_map_physics(True), **kw)


@pytest.mark.skipif(not rust_available(), reason="rust/evrp_core not built")
@pytest.mark.parametrize("traffic", ["off", "synthetic"])
def test_rust_mask_equals_python(traffic):
    """Same masks, observations, random windows and rewards with the Rust
    mask engine as with the Python reference."""
    a, b = _speed_env("python", traffic, 11), _speed_env("rust", traffic, 11)
    assert a._mask_engine is None and b._mask_engine is not None
    rng = np.random.default_rng(0)
    oa, ob = a._get_obs(), b._get_obs()
    for _ in range(400):
        ma, mb = a.action_masks(), b.action_masks()
        assert np.array_equal(ma, mb) and np.array_equal(oa, ob)
        assert a.tw_latest == b.tw_latest
        act = int(rng.choice(np.flatnonzero(ma)))
        oa, ra, da, _, _ = a.step(act)
        ob, rb, db, _, _ = b.step(act)
        assert ra == rb and da == db
        if da:
            oa, _ = a.reset()
            ob, _ = b.reset()


def test_travel_times_vector_equals_scalar():
    net = synthetic_network(MAP, days=2, seed=3).with_day(1)
    st = np.array([s.index for s in MAP.stations])
    for t in (0.1, 7.9, 9.13, 23.99, 31.5):
        for a in (0, 3, st[0]):
            v = net.travel_times(a, st, t)
            assert [float(x) for x in v] == [net.travel_time(a, int(b), t) for b in st]


def test_with_day_shares_tables_without_recomputing():
    net = synthetic_network(MAP, days=3, seed=1)
    d2 = net.with_day(2)
    assert d2.day == 2 and net.day == 0
    assert d2.tt is net.tt and d2.tmin is net.tmin          # shared, not rebuilt


@pytest.mark.parametrize("backend", BACKENDS)
def test_solver_incumbent_and_plan_cost(backend):
    """An incumbent equal to the optimum keeps the answer and proof and never
    needs more search; plan_cost replays a plan exactly."""
    from utils.optimal_solver import plan_cost
    env = tenv(4, (6, 8), traffic="synthetic", time_cost_per_hour=8.0)
    env.reset()
    r = solve_optimal(env, backend=backend)
    assert r.proven and plan_cost(env, r.actions) == pytest.approx(r.cost, abs=1e-9)
    r2 = solve_optimal(env, backend=backend, incumbent=(r.cost, r.actions))
    assert r2.proven and r2.cost == pytest.approx(r.cost) and r2.nodes <= r.nodes
    assert plan_cost(env, r.actions[:-1]) is None


def test_osm_tiles_cover_the_box_and_merge_drops_duplicates(tmp_path):
    """Tiled download pieces: tiles cover the bbox exactly; merging keeps one
    copy of every node/way id and writes nodes before ways."""
    import xml.etree.ElementTree as ET
    from traffic.build_network import merge_osm, overpass_query, tile_bboxes
    tiles = tile_bboxes("77.15,28.57,77.27,28.68", 3)
    assert len(tiles) == 9
    assert min(t[0] for t in tiles) == pytest.approx(28.57)
    assert max(t[2] for t in tiles) == pytest.approx(28.68)
    assert min(t[1] for t in tiles) == pytest.approx(77.15)
    assert max(t[3] for t in tiles) == pytest.approx(77.27)
    area = sum((t[2] - t[0]) * (t[3] - t[1]) for t in tiles)
    assert area == pytest.approx(0.11 * 0.12)
    q = overpass_query(tiles[0])
    assert 'way["highway"~' in q and "charging_station" in q and "(._;>;)" in q
    a, b = tmp_path / "a.osm", tmp_path / "b.osm"
    a.write_text('<osm version="0.6"><node id="1" lat="0" lon="0"/><node id="2" lat="0" lon="1"/>'
                 '<way id="10"><nd ref="1"/><nd ref="2"/><tag k="highway" v="primary"/></way></osm>')
    b.write_text('<osm version="0.6"><way id="10"><nd ref="1"/><nd ref="2"/></way>'
                 '<node id="2" lat="0" lon="1"/><node id="3" lat="1" lon="1"/>'
                 '<way id="11"><nd ref="2"/><nd ref="3"/></way></osm>')
    out = tmp_path / "m.osm"
    counts = merge_osm([str(a), str(b)], str(out))
    assert counts == {"node": 3, "way": 2, "relation": 0}
    tags = [el.tag for el in ET.parse(out).getroot()]
    assert tags == ["node"] * 3 + ["way"] * 2
    # the first copy of way 10 (with its tag) is the one kept
    w10 = [el for el in ET.parse(out).getroot() if el.get("id") == "10"][0]
    assert w10.find("tag") is not None


def test_osm_fetch_retries_the_next_server(tmp_path, monkeypatch):
    """A server error (e.g. HTTP 504) moves on to the next server."""
    import io
    import traffic.build_network as bn
    calls = []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        calls.append(req.full_url)
        if len(calls) == 1:
            raise OSError("HTTP Error 504: Gateway Timeout")
        assert req.get_header("User-agent") == bn.USER_AGENT
        return Resp(b'<osm><node id="1" lat="0" lon="0"/><way id="2"><nd ref="1"/></way></osm>')

    monkeypatch.setattr(bn.urllib.request, "urlopen", fake_urlopen)
    url = bn.fetch("q", str(tmp_path / "t.osm"), servers=("https://a/x", "https://b/x"), wait=0)
    assert url == "https://b/x" and len(calls) == 2


# ── Track 5: density benchmark ─────────────────────────────────────────────
def test_density_paired_ci_and_seeds():
    from benchmarks import density
    from envs.evrp_env import DENSITY_SEED_START
    mean, hw = density.paired_ci([0.01, 0.02, 0.03])
    assert mean == pytest.approx(0.02) and hw == pytest.approx(4.303 * 0.01 / 3 ** 0.5)
    assert density.paired_ci([0.5]) == (0.5, None)
    seeds = {density.route_seed(h, ns, ep) for h in (8.0, 12.0, 18.0, 20.0, 40.0, 60.0)
             for ns in (3, 6, 12) for ep in range(30)}
    assert len(seeds) == 6 * 3 * 30 and min(seeds) >= DENSITY_SEED_START
    with pytest.raises(ValueError):
        density.route_seed(8.0, 3, 1000)


def test_density_counts_deaths_instead_of_crashing(tmp_path, monkeypatch):
    """A method that runs out of battery is counted as a death; the cell
    still finishes and the other methods keep their gaps."""
    import json as _json
    import evaluate
    from benchmarks import density
    monkeypatch.setitem(evaluate.BASELINES, "Reckless", lambda env: 0)   # never charges
    out = str(tmp_path / "d")
    density.main(["--half-sizes", "60", "--stations", "3", "--visit", "4", "--episodes", "3",
                  "--out", out, "--model", "none.zip", "--norm", "none.pkl"])
    cell = _json.load(open(out + ".json"))["cells"][0]
    assert cell["proven"] >= 1
    assert cell["deaths"]["Reckless"] >= 1
    assert cell["gap"]["Smart Rule-Based"] is not None and cell["deaths"]["Smart Rule-Based"] == 0
    assert cell["energy_ratio"] > 1 and cell["opt_charges"] >= 1


def test_density_jobs_give_identical_results(tmp_path):
    import json as _json
    from benchmarks import density
    res = []
    for jobs in ("1", "2"):
        out = str(tmp_path / f"d{jobs}")
        density.main(["--half-sizes", "20,40", "--stations", "3", "--visit", "4", "--episodes", "2",
                      "--jobs", jobs, "--out", out, "--model", "none.zip", "--norm", "none.pkl"])
        res.append(_json.load(open(out + ".json"))["cells"])
    assert res[0] == res[1]


def test_density_benchmark_smoke(tmp_path):
    from benchmarks import density
    out = str(tmp_path / "density")
    density.main(["--half-sizes", "20,40", "--stations", "3,6", "--visit", "4",
                  "--out", out, "--episodes", "2", "--model", "none.zip", "--norm", "none.pkl"])
    md = open(out + ".md").read()
    assert "Smart Rule-Based" in md and "stations" in md and "±" in md


# ── Rust port of the road-network work (utils/traffic.py, build_tables.py) ──
def _has_rust_network():
    try:
        import evrp_core
        return hasattr(evrp_core, "road_tables")
    except ImportError:
        return False


@pytest.mark.skipif(not _has_rust_network(), reason="rust/evrp_core network functions not built")
def test_rust_road_tables_match_networkx(tmp_path):
    """Road tables from the Rust path search equal the networkx ones (tiny
    SUMO network, two days), with 1 and 3 threads."""
    from traffic.build_tables import build_tables, read_edgedata, read_net
    net, days = _tiny_sumo(tmp_path)
    edges, junctions = read_net(net)
    day_speeds = [read_edgedata(d, edges) for d in days]
    nodes = sorted(junctions)[:6]
    ref = build_tables(edges, junctions, day_speeds, nodes, 30.0, backend="python")
    for jobs in (1, 3):
        got = build_tables(edges, junctions, day_speeds, nodes, 30.0, jobs=jobs, backend="rust")
        for x, y in zip(ref, got):
            assert x.shape == y.shape
            assert np.allclose(x, y, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not _has_rust_network(), reason="rust/evrp_core network functions not built")
def test_rust_road_tables_random_graph():
    """Random strongly connected road graph with distinct lengths: Rust and
    networkx agree on every (day, slot, i, j)."""
    from traffic.build_tables import build_tables
    rng = np.random.default_rng(3)
    nj = 60
    edges = {}
    for u in range(nj):                       # a ring keeps it strongly connected
        for v in [(u + 1) % nj, *rng.choice(nj, 3, replace=False)]:
            if v != u:
                edges[f"e{len(edges)}"] = (f"j{u}", f"j{v}", float(rng.uniform(80, 900)),
                                           float(rng.choice([8.3, 13.9, 16.7])))
    junctions = {f"j{u}": (0.0, 0.0) for u in range(nj)}
    day_speeds = [{eid: np.clip(e[3] * rng.uniform(0.2, 1.0, 96), 0.5, e[3]) for eid, e in edges.items()}
                  for _ in range(2)]
    nodes = [f"j{u}" for u in rng.choice(nj, 8, replace=False)]
    ref = build_tables(edges, junctions, day_speeds, nodes, 35.0, backend="python")
    got = build_tables(edges, junctions, day_speeds, nodes, 35.0, jobs=4, backend="rust")
    for x, y in zip(ref, got):
        assert np.allclose(x, y, rtol=1e-12, atol=1e-12)


# ── plan A: batched Rust env (envs/rust_vec_env.py, evrp_core.BatchEnv) ────
def _has_batch_env():
    try:
        import evrp_core
        return hasattr(evrp_core, "BatchEnv") and hasattr(evrp_core, "synthetic_tables")
    except ImportError:
        return False


needs_batch = pytest.mark.skipif(not _has_batch_env(), reason="rust/evrp_core BatchEnv not built")


@needs_batch
@pytest.mark.parametrize("days", [1, 4])
def test_synthetic_tables_rust_identical(days, monkeypatch):
    """Synthetic traffic tables built in Rust are bit-identical to numpy's."""
    import utils.traffic as T
    from utils.world import generate_world
    for world in (MAP, CITY, generate_world(num_customers=25, num_stations=8, seed=4)):
        nets = {}
        for backend in ("python", "auto"):
            monkeypatch.setattr(T, "SYNTHETIC_BACKEND", backend)
            nets[backend] = synthetic_network(world, days=days, seed=11)
        a, b = nets["python"], nets["auto"]
        assert b.source == "synthetic" and b.names == a.names
        for k in ("dist", "tt", "ef", "fmin", "fmax", "tmin", "emin_dist"):
            assert np.array_equal(getattr(a, k), getattr(b, k)), k
        assert b.with_day(days - 1).travel_time(1, 2, 9.3) == a.with_day(days - 1).travel_time(1, 2, 9.3)


def _batch_env_fn(kind, i):
    from stable_baselines3.common.monitor import Monitor
    from utils.world import CITY_GRID, CITY_TW_OBS_SCALE, random_map_physics

    def f():
        enc = dict(station_encoder=True, max_stations=12, seed=100 + i)
        city = dict(grid_size=CITY_GRID, tw_obs_scale=CITY_TW_OBS_SCALE,
                    **{k: list(v) for k, v in CITY_WINDOWS.items()}, **random_map_physics(True))
        if kind == "abstract":        # v6: sample map, random orders and windows
            env = EVRPEnv(fixed_world=MAP, randomize_order=True, visit_range=(3, 12),
                          time_windows="random", tw_prob=0.5, **enc)
        elif kind == "abstract_random":
            env = EVRPEnv(num_customers=20, randomize_world=True, station_range=(3, 10),
                          visit_range=(5, 15), time_windows="random", tw_prob=0.5, **enc)
        elif kind == "map_windows":
            tw = load_world(os.path.join(ROOT, "examples", "sample_map_tw.json"))
            env = EVRPEnv(fixed_world=tw, randomize_order=False, time_windows="map", **enc)
        elif kind == "city":          # v7 / v7w
            env = EVRPEnv(fixed_world=CITY, randomize_order=True, visit_range=(10, 22),
                          physics_obs=True, time_windows="random", tw_prob=0.6, traffic="off",
                          **enc, **{k: v for k, v in city.items() if k != "grid_size"
                                    and k not in random_map_physics(True)})
        elif kind == "city_random":
            env = EVRPEnv(num_customers=30, randomize_world=True, station_range=(3, 10),
                          visit_range=(10, 22), physics_obs=True, time_windows="random",
                          tw_prob=0.6, traffic="off", **enc, **city)
        elif kind == "traffic_lambda":   # v8
            env = EVRPEnv(num_customers=30, randomize_world=True, station_range=(3, 10),
                          visit_range=(10, 22), physics_obs=True, time_windows="random",
                          tw_prob=0.5, traffic="synthetic", traffic_days=3,
                          lambda_range=(0, 20), lambda_obs=True, **enc, **city)
        elif kind == "traffic_fixed":    # fixed map, synthetic traffic, fixed lambda
            env = EVRPEnv(fixed_world=CITY, randomize_order=True, visit_range=(10, 20),
                          physics_obs=True, time_windows="random", tw_prob=1.0,
                          traffic="synthetic", traffic_days=2, time_cost_per_hour=10.0,
                          tw_obs_scale=CITY_TW_OBS_SCALE, **enc,
                          **{k: list(v) for k, v in CITY_WINDOWS.items()})
        elif kind == "road_file":        # a map that carries its own road network
            net_world = with_network(CITY, synthetic_network(CITY, days=2, seed=5))
            env = EVRPEnv(fixed_world=net_world, randomize_order=True, visit_range=(8, 16),
                          physics_obs=True, traffic="map", time_windows="off", **enc)
        else:
            raise ValueError(kind)
        return Monitor(env)
    return f


BATCH_KINDS = ["abstract", "abstract_random", "map_windows", "city", "city_random",
               "traffic_lambda", "traffic_fixed", "road_file"]


@needs_batch
@pytest.mark.parametrize("kind", BATCH_KINDS)
def test_rust_vec_env_matches_python(kind):
    """RustVecEnv and SubprocVecEnv over the Python env (what --subproc
    trains with), same seeds and actions: same observations, masks, rewards,
    dones, terminal observations and end-of-episode summaries, over many
    episodes, bit for bit."""
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from envs.rust_vec_env import RustVecEnv
    n = 3
    py = SubprocVecEnv([_batch_env_fn(kind, i) for i in range(n)])
    rs = RustVecEnv([_batch_env_fn(kind, i) for i in range(n)])
    o_py, o_rs = py.reset(), rs.reset()
    assert np.array_equal(o_rs, o_py)
    rng = np.random.default_rng(1)
    episodes = 0
    for step in range(400):
        m_py = np.stack(py.env_method("action_masks"))
        m_rs = np.stack(rs.env_method("action_masks"))
        assert np.array_equal(m_py, m_rs), f"mask differs at step {step}"
        acts = np.array([int(rng.choice(np.flatnonzero(m))) for m in m_py])
        o_py, r_py, d_py, i_py = py.step(acts)
        o_rs, r_rs, d_rs, i_rs = rs.step(acts)
        assert np.array_equal(d_py, d_rs)
        assert r_rs.dtype == r_py.dtype and np.array_equal(r_rs, r_py), f"reward differs at step {step}"
        assert np.array_equal(o_rs, o_py), f"observation differs at step {step}"
        for a, b in zip(i_py, i_rs):
            if "terminal_observation" in a:
                episodes += 1
                assert np.array_equal(b["terminal_observation"], a["terminal_observation"])
                assert b["episode"]["l"] == a["episode"]["l"]
                assert b["episode"]["r"] == pytest.approx(a["episode"]["r"], abs=1e-6)
                for k, v in a.items():
                    if k in ("terminal_observation", "episode"):
                        continue
                    if isinstance(v, float) and np.isnan(v):
                        assert np.isnan(b[k])
                    else:
                        assert b[k] == pytest.approx(v, abs=1e-9), k
    assert episodes >= 10
    py.close()


@needs_batch
def test_rust_vec_env_death_and_visit_range():
    """An action that can't be driven (a padding slot) ends the episode with
    EVRPEnv's death penalty; env_method still reaches the Python envs
    (curriculum)."""
    from envs.rust_vec_env import RustVecEnv
    rs = RustVecEnv([_batch_env_fn("traffic_fixed", 0)])
    rs.reset()
    base = rs.bases[0]
    expected = -float(base._death_penalty())        # same state as the Rust episode
    bad = np.array([rs.action_space.n - 1])        # slot 12 does not exist on this map
    _, r, d, info = rs.step(bad)
    assert d[0] and info[0]["dead"] and "terminal_observation" in info[0]
    assert r[0] == pytest.approx(expected, rel=1e-6)
    rs.env_method("set_visit_range", (4, 4))
    assert rs.get_attr("visit_range")[0] == (4, 4)


@needs_batch
def test_rust_vec_env_same_training():
    """Short PPO training through RustVecEnv gives the same network as
    through SubprocVecEnv (same seed)."""
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    from envs.rust_vec_env import RustVecEnv
    from envs.evrp_env import station_encoder_layout
    from policies.station_encoder import StationEncoderPolicy
    lay = station_encoder_layout(physics=True)
    params = {}
    for name, cls in (("py", SubprocVecEnv), ("rs", RustVecEnv)):
        venv = VecNormalize(cls([_batch_env_fn("city_random", i) for i in range(4)]),
                            norm_obs=False, norm_reward=True, clip_obs=10.0)
        torch.manual_seed(0)
        model = MaskablePPO(StationEncoderPolicy, venv, n_steps=64, batch_size=64, n_epochs=2,
                            seed=3, device="cpu",
                            policy_kwargs=dict(global_dim=lay["global_dim"], row_dim=lay["row_dim"],
                                               slots=12))
        model.learn(total_timesteps=512)
        params[name] = torch.cat([p.detach().flatten() for p in model.policy.parameters()])
        venv.close()
    assert torch.equal(params["py"], params["rs"])
