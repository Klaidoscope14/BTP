"""
Density benchmark (Track 5): how the agent and the baselines do on sparse
and dense maps, for customers and for stations, against the exact optimum.

Two densities, varied independently on random maps with routes of a fixed
length (--visit stops):
  * stop density    = route stops per km²: the map's half-size changes (a
                      small city = dense stops, short legs; a large one =
                      sparse stops, long legs, more charging)
  * station density = stations per km²: number of stations on that map
For every cell: mean gap to the optimum (with its standard error) and the gap
on the controllable cost (total minus the direct-route distance cost) per
method, over test-seed routes the solver proved optimal.

    python benchmarks/density.py --city --half-sizes 8,12,18 --stations 3,6,12 \
        --visit 15 --episodes 30 --out outputs/density
    -> outputs/density.json, outputs/density.md, outputs/density_<method>.png

Model: --model/--norm (default: the shipped model); its train_config decides
the observation. Use --jobs N on many cores (AWS): cells run in parallel.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from envs.evrp_env import TEST_SEED_START, EVRPEnv  # noqa: E402

METHODS = ("PPO Agent", "Smart Rule-Based", "Greedy Cheapest", "Charge When Forced")


def _model_obs_dim(args):
    """Observation size the model was trained with (None if no model)."""
    if not args.model or not os.path.exists(args.model):
        return None
    from sb3_contrib import MaskablePPO
    return MaskablePPO.load(args.model, device="cpu").observation_space.shape[0]


def run_cell(args, half: float, ns: int) -> dict:
    import evaluate
    ek = evaluate.env_settings(args)
    if ek.get("station_encoder") and ns > ek.get("max_stations", 12):
        raise SystemExit(f"{ns} stations exceed the model's {ek['max_stations']} slots")

    nc = max(40, 2 * args.visit)            # customers on the map (route picks --visit)

    def factory(ep=0):
        return EVRPEnv(num_customers=nc, num_stations=ns, num_visit=args.visit,
                       grid_size=half,
                       world_seed_pool=[TEST_SEED_START + int(7919 * half) + 131 * ns + ep],
                       **ek)

    methods = dict(evaluate.BASELINES)
    # a fixed-slot model (not a station encoder) only runs on its own station count
    agent = None
    if ek.get("station_encoder") or factory().observation_space.shape[0] == _model_obs_dim(args):
        agent = evaluate.load_agent(args.model, args.norm, factory(), quiet=True)
    if agent is not None:
        methods = {"PPO Agent": agent, **methods}
    opt = evaluate.make_optimal_policy(args.optimal_time, args.solver_backend)
    gaps = {m: [] for m in methods}
    ctrl = {m: [0.0, 0.0] for m in methods}           # (sum method ctrl, sum optimum ctrl)
    proven = 0
    for ep in range(args.episodes):
        o = evaluate.run_episode(factory(ep), opt)
        if not o.get("proven", True):
            continue
        proven += 1
        o_ctrl = o["objective"] - o["route_distance_cost"]
        for m, pol in methods.items():
            info = evaluate.run_episode(factory(ep), pol)
            gaps[m].append(info["objective"] / o["objective"] - 1)
            ctrl[m][0] += info["objective"] - info["route_distance_cost"]
            ctrl[m][1] += o_ctrl
    area = (2 * half) ** 2
    return {"half_size": half, "stations": ns,
            "stop_density": args.visit / area, "station_density": ns / area, "proven": proven,
            "gap": {m: float(np.mean(g)) if g else None for m, g in gaps.items()},
            "gap_se": {m: float(np.std(g) / np.sqrt(len(g))) if len(g) > 1 else None
                       for m, g in gaps.items()},
            "ctrl_gap": {m: (c[0] / c[1] - 1) if c[1] > 1e-9 else None for m, c in ctrl.items()}}


def write_outputs(cells, args):
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump(cells, f, indent=2)
    cs = sorted({c["half_size"] for c in cells})
    ss = sorted({c["stations"] for c in cells})
    unit = "km" if args.city else "unit"
    lines = [f"# Density benchmark ({args.episodes} routes of {args.visit} stops per cell)", "",
             "Rows: map size (stops per " + unit + "², sparse at the bottom); columns: stations "
             "(stations per " + unit + "²).", ""]

    def row_label(h):
        return f"{2 * h:g}×{2 * h:g} ({args.visit / (2 * h) ** 2:.3f})"

    def col_label(ns):
        return f"{ns} ({ns / (2 * cs[len(cs) // 2]) ** 2:.3f} @ mid size)"
    for key, title in (("gap", "Gap to the optimum"), ("ctrl_gap", "Gap on the controllable cost")):
        lines += [f"## {title}", ""]
        for m in METHODS:
            if not any(c[key].get(m) is not None for c in cells):
                continue
            lines += [f"**{m}**", "",
                      "| map (stops/" + unit + "²) \\ stations | " + " | ".join(map(col_label, ss)) + " |",
                      "|---" * (len(ss) + 1) + "|"]
            for h in cs:
                row = [next((c for c in cells if c["half_size"] == h and c["stations"] == ns), None)
                       for ns in ss]
                vals = []
                for r in row:
                    if not r or r[key].get(m) is None:
                        vals.append("-")
                    elif key == "gap" and r["gap_se"].get(m) is not None:
                        vals.append(f"{100 * r[key][m]:.1f}% ± {100 * r['gap_se'][m]:.1f}")
                    else:
                        vals.append(f"{100 * r[key][m]:.1f}%")
                lines.append(f"| {row_label(h)} | " + " | ".join(vals) + " |")
            lines.append("")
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
    p.add_argument("--jobs", type=int, default=1)
    # everything evaluate.py understands (model, --city, --tw-prob, --episodes, ...)
    own, rest = p.parse_known_args(argv)
    args = evaluate.parse_args(rest + ["--optimal"])
    for k, v in vars(own).items():
        setattr(args, k, v)
    sizes = own.half_sizes or ("8,12,18" if args.city else "20,40,60")
    cells_in = [(float(h), int(ns)) for h in sizes.split(",")
                for ns in own.stations.split(",")]
    if own.jobs > 1:
        with ProcessPoolExecutor(own.jobs) as ex:
            cells = list(ex.map(run_cell, [args] * len(cells_in), *zip(*cells_in)))
    else:
        cells = [run_cell(args, nc, ns) for nc, ns in cells_in]
    write_outputs(cells, args)
    print(open(args.out + ".md").read())


if __name__ == "__main__":
    main()
