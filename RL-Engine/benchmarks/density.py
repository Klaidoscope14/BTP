"""
Density benchmark (Track 5): how the agent and the baselines do on sparse
and dense maps, for customers and for stations, against the exact optimum.

Two densities, varied independently on random maps with routes of a fixed
length (--visit stops):
  * stop density    = route stops per km²: the map's half-size changes (a
                      small city = dense stops, short legs; a large one =
                      sparse stops, long legs, more charging)
  * station density = stations per km²: number of stations on that map.
                      Stations are not spread uniformly: generate_world puts
                      them in a ring around the depot, at 0.25-0.75 of the
                      half-size, evenly spaced in angle with some jitter.

For every cell (map size x station count), over routes the solver proved
optimal:
  * difficulty: mean route energy / battery capacity (driving the route
    directly) and the optimum's mean number of charges. Cells where the ratio
    is below 1 need no charging, so every method scores 0 there.
  * gap to the optimum per method (mean +- standard error) and the gap on the
    controllable cost (total minus the direct-route distance cost, ratio of
    totals); battery deaths are counted, not averaged in
  * paired difference to the agent: every method runs on the same routes, so
    for each method the per-route gap minus the agent's gap, with a 95%
    confidence interval (t distribution) and how often the agent is cheaper
Routes come from their own seed range (envs.evrp_env.DENSITY_SEED_START),
disjoint from training, early-stopping, validation and test seeds.

    python benchmarks/density.py --city --half-sizes 8,12,18 --stations 3,6,12 \
        --visit 15 --episodes 30 --jobs 0 --out outputs/density
    -> outputs/density.json, outputs/density.md, outputs/density_<method>.png

Model: --model/--norm (default: the shipped model); its train_config decides
the observation. --jobs N runs (cell, route) pairs in N processes (0 = one per
core); results are identical to --jobs 1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from envs.evrp_env import DENSITY_SEED_START, EVRPEnv  # noqa: E402

METHODS = ("PPO Agent", "Smart Rule-Based", "Greedy Cheapest", "Charge When Forced")
REF = "PPO Agent"            # paired differences are taken against this method
# two-sided 95% t critical values for 1..30 degrees of freedom
_T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)


def t95(df: int) -> float:
    if df < 1:
        return float("nan")
    if df <= 30:
        return _T95[df - 1]
    return 2.0 if df <= 60 else (1.98 if df <= 120 else 1.96)


def paired_ci(diffs):
    """(mean, half-width of the 95% CI) of paired differences; half-width is
    None with fewer than two pairs."""
    d = np.asarray(diffs, dtype=float)
    if len(d) == 0:
        return None, None
    if len(d) < 2:
        return float(d.mean()), None
    return float(d.mean()), float(t95(len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)))


def route_seed(half: float, ns: int, ep: int) -> int:
    """Seed of route `ep` in the cell (half-size, stations), unique per cell."""
    if not (0 <= ep < 1000 and 0 < ns < 100):
        raise ValueError("density routes need episodes < 1000 and stations < 100")
    return DENSITY_SEED_START + (int(round(half * 10)) * 100 + ns) * 1000 + ep


# ── one route: the optimum, then every method on the same route ────────────
_CACHE = {}          # per process: env settings and methods per cell


def _init_worker():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)


def _model_obs_dim(args):
    """Observation size the model was trained with (None if no model)."""
    if not args.model or not os.path.exists(args.model):
        return None
    from sb3_contrib import MaskablePPO
    return MaskablePPO.load(args.model, device="cpu").observation_space.shape[0]


def _cell(args, half: float, ns: int):
    """(factory, methods) for a cell, built once per process."""
    key = (half, ns)
    if key in _CACHE:
        return _CACHE[key]
    import evaluate
    ek = evaluate.env_settings(args)
    if ek.get("station_encoder") and ns > ek.get("max_stations", 12):
        raise SystemExit(f"{ns} stations exceed the model's {ek['max_stations']} slots")
    nc = max(40, 2 * args.visit)            # customers on the map (route picks --visit)

    def factory(ep=0):
        return EVRPEnv(num_customers=nc, num_stations=ns, num_visit=args.visit,
                       grid_size=half, world_seed_pool=[route_seed(half, ns, ep)], **ek)

    methods = dict(evaluate.BASELINES)
    # a fixed-slot model (not a station encoder) only runs on its own station count
    if ek.get("station_encoder") or factory().observation_space.shape[0] == _model_obs_dim(args):
        agent = evaluate.load_agent(args.model, args.norm, factory(), quiet=True)
        if agent is not None:
            methods = {REF: agent, **methods}
    _CACHE[key] = (factory, methods)
    return _CACHE[key]


def run_route(args, half: float, ns: int, ep: int) -> dict:
    import evaluate
    factory, methods = _cell(args, half, ns)
    probe = factory(ep)
    out = {"half_size": half, "stations": ns, "ep": ep, "seed": route_seed(half, ns, ep),
           "energy_ratio": float(probe.e_prefix[-1] / probe.world.battery_capacity)}
    opt = evaluate.make_optimal_policy(args.optimal_time, args.solver_backend)
    o = evaluate.run_episode(factory(ep), opt)
    out["proven"] = bool(o.get("proven")) and not o.get("dead")
    if not out["proven"]:
        return out
    out["opt"] = {"objective": o["objective"], "ctrl": o["objective"] - o["route_distance_cost"],
                  "charges": o["num_charges"]}
    out["methods"] = {}
    for m, pol in methods.items():
        info = evaluate.run_episode(factory(ep), pol)
        out["methods"][m] = ({"dead": True} if info.get("dead") else
                             {"objective": info["objective"],
                              "ctrl": info["objective"] - info["route_distance_cost"]})
    return out


def _run_task(task):
    args, half, ns, ep = task
    return run_route(args, half, ns, ep)


# ── one cell: aggregate its routes ──────────────────────────────────────────
def summarize(routes, half: float, ns: int, visit: int) -> dict:
    routes = sorted(routes, key=lambda r: r["ep"])
    done = [r for r in routes if r["proven"]]
    names = list(dict.fromkeys(m for r in done for m in r["methods"]))
    gap, gap_se, ctrl, deaths, paired = {}, {}, {}, {}, {}
    for m in names:
        alive = [r for r in done if not r["methods"][m].get("dead")]
        deaths[m] = len(done) - len(alive)
        g = [r["methods"][m]["objective"] / r["opt"]["objective"] - 1 for r in alive]
        gap[m] = float(np.mean(g)) if g else None
        gap_se[m] = float(np.std(g) / np.sqrt(len(g))) if len(g) > 1 else None
        base = sum(r["opt"]["ctrl"] for r in alive)
        ctrl[m] = (sum(r["methods"][m]["ctrl"] for r in alive) / base - 1) if base > 1e-9 else None
    if REF in names:
        for m in names:
            if m == REF:
                continue
            both = [r for r in done if not r["methods"][m].get("dead")
                    and not r["methods"][REF].get("dead")]
            d = [(r["methods"][m]["objective"] - r["methods"][REF]["objective"])
                 / r["opt"]["objective"] for r in both]
            mean, hw = paired_ci(d)
            paired[m] = {"n": len(d), "mean": mean, "ci95": hw,
                         "agent_cheaper": (float(np.mean([x > 1e-9 for x in d])) if d else None)}
    area = (2 * half) ** 2
    return {"half_size": half, "stations": ns,
            "stop_density": visit / area, "station_density": ns / area,
            "episodes": len(routes), "proven": len(done), "skipped": len(routes) - len(done),
            "energy_ratio": float(np.mean([r["energy_ratio"] for r in routes])) if routes else None,
            "opt_charges": float(np.mean([r["opt"]["charges"] for r in done])) if done else None,
            "gap": gap, "gap_se": gap_se, "ctrl_gap": ctrl, "deaths": deaths, "paired": paired}


def run_cells(args, cells, jobs: int = 1):
    """Every (cell, route) pair, serial or in `jobs` processes; results are
    merged per cell in seed order, so they do not depend on `jobs`."""
    _CACHE.clear()                  # settings may differ from an earlier call in this process
    tasks = [(args, h, ns, ep) for h, ns in cells for ep in range(args.episodes)]
    if jobs > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(min(jobs, len(tasks)), mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker) as ex:
            results = list(ex.map(_run_task, tasks))
    else:
        results = [_run_task(t) for t in tasks]
    by_cell = {c: [] for c in cells}
    for r in results:
        by_cell[(r["half_size"], r["stations"])].append(r)
    return [summarize(by_cell[(h, ns)], h, ns, args.visit) for h, ns in cells]


# ── outputs ─────────────────────────────────────────────────────────────────
def settings(args) -> dict:
    """Everything that decides the numbers, stored with them."""
    cfg = os.path.join(os.path.dirname(args.model or ""), "train_config.json")
    sha = None
    if args.model and os.path.exists(cfg):
        with open(cfg, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()[:12]
    return {"model": args.model if args.model and os.path.exists(args.model) else None,
            "norm": args.norm if args.norm and os.path.exists(args.norm) else None,
            "train_config_sha256": sha, "city": bool(args.city), "visit": args.visit,
            "episodes": args.episodes, "tw_prob": args.tw_prob,
            "traffic": args.traffic, "time_cost": args.time_cost,
            "solver": args.solver_backend, "optimal_time": args.optimal_time,
            "seeds": f"{DENSITY_SEED_START} + (round(10*half)*100 + stations)*1000 + route"}


def _fmt(v, pct=True):
    return "-" if v is None else (f"{100 * v:.1f}%" if pct else f"{v:.2f}")


def write_outputs(cells, args):
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    st = settings(args)
    with open(args.out + ".json", "w") as f:
        json.dump({"settings": st, "cells": cells}, f, indent=2)
    cs = sorted({c["half_size"] for c in cells})
    ss = sorted({c["stations"] for c in cells})
    unit = "km" if args.city else "unit"

    def cell(h, ns):
        return next((c for c in cells if c["half_size"] == h and c["stations"] == ns), None)

    def row_label(h):
        return f"{2 * h:g}×{2 * h:g} ({args.visit / (2 * h) ** 2:.3f})"

    def col_label(ns):
        return f"{ns} ({ns / (2 * cs[len(cs) // 2]) ** 2:.3f} @ mid size)"

    def table(fn):
        out = ["| map (stops/" + unit + "²) \\ stations | " + " | ".join(map(col_label, ss)) + " |",
               "|---" * (len(ss) + 1) + "|"]
        for h in cs:
            out.append(f"| {row_label(h)} | " + " | ".join(
                fn(cell(h, ns)) if cell(h, ns) else "-" for ns in ss) + " |")
        return out + [""]

    lines = [f"# Density benchmark ({args.episodes} routes of {args.visit} stops per cell)", "",
             "Settings: " + ", ".join(f"{k}={v}" for k, v in st.items()), "",
             "Rows: map size (stops per " + unit + "², sparse at the bottom); columns: stations "
             "(stations per " + unit + "²). Stations sit in a ring around the depot.", "",
             "## Difficulty", "",
             "Route energy ÷ battery (direct driving), optimum's charges, routes proven optimal.", ""]
    lines += table(lambda c: f"{_fmt(c['energy_ratio'], False)} · {_fmt(c['opt_charges'], False)} "
                             f"charges · {c['proven']}/{c['episodes']}")
    for key, title in (("gap", "Gap to the optimum"), ("ctrl_gap", "Gap on the controllable cost")):
        lines += [f"## {title}", ""]
        for m in METHODS:
            if not any(c[key].get(m) is not None for c in cells):
                continue

            def val(c, m=m, key=key):
                v = c[key].get(m)
                if v is None:
                    return "-"
                s = (f"{100 * v:.1f}% ± {100 * c['gap_se'][m]:.1f}"
                     if key == "gap" and c["gap_se"].get(m) is not None else f"{100 * v:.1f}%")
                return s + (f" ({c['deaths'][m]} died)" if c["deaths"].get(m) else "")
            lines += [f"**{m}**", ""] + table(val)
    if any(c["paired"] for c in cells):
        lines += ["## Paired difference to the agent", "",
                  "Per route: method's cost minus the agent's, ÷ optimum; mean [95% CI], "
                  "share of routes where the agent is cheaper.", ""]
        for m in METHODS:
            if m == REF or not any(m in c["paired"] for c in cells):
                continue

            def pv(c, m=m):
                p = c["paired"].get(m)
                if not p or p["mean"] is None:
                    return "-"
                ci = f" [{100 * (p['mean'] - p['ci95']):+.1f}, {100 * (p['mean'] + p['ci95']):+.1f}]" \
                    if p["ci95"] is not None else ""
                return f"{100 * p['mean']:+.1f}%{ci}, {100 * p['agent_cheaper']:.0f}%"
            lines += [f"**{m} − agent**", ""] + table(pv)
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(lines))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for m in METHODS:
            grid = np.full((len(cs), len(ss)), np.nan)
            for c in cells:
                v = c["ctrl_gap"].get(m)
                if v is not None:
                    grid[cs.index(c["half_size"]), ss.index(c["stations"])] = 100 * v
            if np.isnan(grid).all():
                continue
            fig, ax = plt.subplots(figsize=(4.8, 3.6))
            im = ax.imshow(grid, cmap="Blues", origin="lower")
            ax.set_xticks(range(len(ss)), ss)
            ax.set_yticks(range(len(cs)), [f"{2 * h:g}" for h in cs])
            ax.set_xlabel("stations on the map")
            ax.set_ylabel(f"map width ({unit}); larger = sparser stops")
            ax.set_title(f"{m}: controllable-cost gap (%)", fontsize=10)
            for i in range(len(cs)):
                for j in range(len(ss)):
                    if not np.isnan(grid[i, j]):
                        ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center", fontsize=9)
            fig.colorbar(im)
            fig.tight_layout()
            fig.savefig(f"{args.out}_{m.split()[0].lower()}.png", dpi=150)
            plt.close(fig)
    except ImportError:
        pass


def main(argv=None):
    import evaluate
    p = argparse.ArgumentParser(description="Sparse vs dense maps (Track 5)")
    p.add_argument("--half-sizes", default=None,
                   help="map half-sizes (stop density); default 8,12,18 km with --city, else 20,40,60")
    p.add_argument("--stations", default="3,6,12", help="stations on the map")
    p.add_argument("--visit", type=int, default=15, help="customers per route")
    p.add_argument("--out", default=os.path.join("outputs", "density"))
    p.add_argument("--jobs", type=int, default=1,
                   help="processes over (cell, route) pairs; 0 = one per core")
    # everything evaluate.py understands (model, --city, --tw-prob, --episodes, ...)
    own, rest = p.parse_known_args(argv)
    args = evaluate.parse_args(rest + ["--optimal"])
    for k, v in vars(own).items():
        setattr(args, k, v)
    sizes = own.half_sizes or ("8,12,18" if args.city else "20,40,60")
    cells = [(float(h), int(ns)) for h in sizes.split(",") for ns in own.stations.split(",")]
    for h, ns in cells:
        route_seed(h, ns, args.episodes - 1)          # check the seed scheme fits
    jobs = own.jobs if own.jobs > 0 else (os.cpu_count() or 1)
    results = run_cells(args, cells, jobs)
    write_outputs(results, args)
    print(open(args.out + ".md").read())


if __name__ == "__main__":
    main()
