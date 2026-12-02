"""
SUMO output -> RoadNetwork tables + a map (Track 4, phase 4).

Inputs (from build_network.py and simulate_day.py):
  --net       city.net.xml                SUMO road network
  --days      day0.edgedata.xml ...       one edgeData file per simulated day
                                          (15-minute intervals, travel times per edge)
  --stations  stations.json (optional)    charging points [{"name", "x", "y"}] in net
                                          coordinates; else random junctions
Outputs:
  <out>.npz    RoadNetwork (road distance, travel time and energy factor per
               day x 96 slots x node x node)
  <out>.json   map in km (CITY_PARAMS van) whose "network" points at the .npz

Only the standard library and networkx are needed here, so tables can be
built anywhere; SUMO itself runs in simulate_day.py (on AWS).

    python traffic/build_tables.py --net delhi.net.xml --days day*.edgedata.xml \
        --customers 40 --stations-file stations.json --out examples/delhi_map
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402

from utils.traffic import SLOT_HOURS, SLOTS_PER_DAY, RoadNetwork  # noqa: E402
from utils.world import CITY_PARAMS  # noqa: E402


def read_net(path: str):
    """Edges of a SUMO network: id -> (from junction, to junction, length m,
    free-flow speed m/s); junction id -> (x, y) in metres."""
    root = ET.parse(path).getroot()
    junctions = {j.get("id"): (float(j.get("x")), float(j.get("y")))
                 for j in root.iter("junction") if j.get("type") != "internal"}
    edges = {}
    for e in root.iter("edge"):
        if e.get("function") == "internal":
            continue
        lanes = e.findall("lane")
        if not lanes or e.get("from") not in junctions or e.get("to") not in junctions:
            continue
        length = float(lanes[0].get("length"))
        speed = max(float(l.get("speed")) for l in lanes)
        edges[e.get("id")] = (e.get("from"), e.get("to"), length, speed)
    return edges, junctions


def read_edgedata(path: str, edges: dict, slots: int = SLOTS_PER_DAY,
                  slot_s: float = SLOT_HOURS * 3600):
    """Mean speed (m/s) per edge per slot from one SUMO edgeData file.
    Edges or slots without traffic keep their free-flow speed."""
    speed = {eid: np.full(slots, e[3]) for eid, e in edges.items()}
    for interval in ET.parse(path).getroot().iter("interval"):
        s = int(float(interval.get("begin")) // slot_s) % slots
        for ed in interval.iter("edge"):
            eid = ed.get("id")
            if eid not in speed:
                continue
            v = ed.get("speed")
            if v is not None and float(v) > 0.1:
                speed[eid][s] = min(float(v), edges[eid][3])
    return speed


def snap(points, junctions):
    """Nearest junction for each (x, y) point."""
    ids = list(junctions)
    xy = np.array([junctions[i] for i in ids])
    out = []
    for x, y in points:
        out.append(ids[int(np.argmin(((xy - (x, y)) ** 2).sum(axis=1)))])
    return out


def energy_factor(v: float, v_ref: float, v_free: float, aero_share: float = 0.3,
                  stop_go: float = 0.3) -> float:
    """Same law as utils.traffic.synthetic_network: aerodynamic share grows
    with (v / v_ref)^2, plus stop-and-go losses when slower than free flow."""
    share = v / v_free if v_free > 0 else 1.0
    return (1.0 - aero_share) + aero_share * (v / v_ref) ** 2 + stop_go * max(0.0, 1.0 - share)


_SLOT = {}      # per-process state for _slot_tables (set before the pool forks)


def _slot_tables(task):
    """(d, s, tt (n, n), ef (n, n)) for day d, slot s: fastest paths between
    every pair of nodes on that slot's edge speeds."""
    d, s = task
    g, edges, day_speeds, nodes, v_ref = (_SLOT[k] for k in ("g", "edges", "speeds", "nodes", "v_ref"))
    n = len(nodes)
    tt = np.zeros((n, n))
    ef = np.ones((n, n))
    speeds = day_speeds[d]
    for u, v, data in g.edges(data=True):
        sp = speeds[data["eid"]][s]
        data["ts"] = data["length"] / sp
        data["f"] = energy_factor(sp, v_ref, edges[data["eid"]][3]) * data["length"]
    for i, src in enumerate(nodes):
        times, paths = nx.single_source_dijkstra(g, src, weight="ts")
        for j, dst in enumerate(nodes):
            if i == j:
                continue
            p = paths[dst]
            tt[i, j] = times[dst] / 3600.0
            length = sum(g[u][v]["length"] for u, v in zip(p, p[1:]))
            ef[i, j] = (sum(g[u][v]["f"] for u, v in zip(p, p[1:])) / length
                        if length > 0 else 1.0)
    return d, s, tt, ef


def _rust_tables():
    try:
        import evrp_core
        return evrp_core if hasattr(evrp_core, "road_tables") else None
    except ImportError:
        return None


def build_tables(edges, junctions, day_speeds, node_junctions, v_ref_kmh: float, jobs: int = 1,
                 backend: str = "auto"):
    """(dist km, tt h, ef) for the given nodes: per day and slot, fastest paths
    between every pair of nodes on that slot's edge speeds. jobs > 1 computes
    the (day, slot) tables in that many processes (same result).
    backend: "rust" (rust/evrp_core, threads), "python" (networkx, this file)
    or "auto" (Rust when built). Both use the same path weights and sums; only
    exact ties between equally fast paths may pick a different path."""
    core = _rust_tables() if backend in ("auto", "rust") else None
    if backend == "rust" and core is None:
        raise ImportError("backend='rust' but evrp_core.road_tables is not built")
    if core is not None:
        return _build_tables_rust(core, edges, day_speeds, node_junctions, v_ref_kmh, jobs)
    n = len(node_junctions)
    days = len(day_speeds)
    v_ref = v_ref_kmh / 3.6
    dist = np.zeros((n, n))
    tt = np.zeros((days, SLOTS_PER_DAY, n, n))
    ef = np.ones((days, SLOTS_PER_DAY, n, n))
    # road distance: the fastest path at free flow
    g = nx.DiGraph()
    for eid, (a, b, length, vmax) in edges.items():
        if not g.has_edge(a, b) or g[a][b]["t"] > length / vmax:
            g.add_edge(a, b, t=length / vmax, length=length, eid=eid)
    for i, src in enumerate(node_junctions):
        _, paths = nx.single_source_dijkstra(g, src, weight="t")
        for j, dst in enumerate(node_junctions):
            if i != j:
                if dst not in paths:
                    raise ValueError(f"node {j} is not reachable from node {i} on the road network")
                p = paths[dst]
                dist[i, j] = sum(g[u][v]["length"] for u, v in zip(p, p[1:])) / 1000.0
    _SLOT.update(g=g, edges=edges, speeds=day_speeds, nodes=list(node_junctions), v_ref=v_ref)
    tasks = [(d, s) for d in range(days) for s in range(SLOTS_PER_DAY)]
    if jobs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(jobs) as pool:
            results = pool.imap_unordered(_slot_tables, tasks, chunksize=4)
            for d, s, t, f in results:
                tt[d, s], ef[d, s] = t, f
    else:
        for task in tasks:
            d, s, t, f = _slot_tables(task)
            tt[d, s], ef[d, s] = t, f
    return dist, tt, ef


def _build_tables_rust(core, edges, day_speeds, node_junctions, v_ref_kmh, jobs):
    """build_tables on the Rust side. The graph keeps, like the networkx
    version, one edge per (from, to) junction pair: the fastest at free flow
    (first one listed on equal times)."""
    best = {}
    for eid, (a, b, length, vmax) in edges.items():
        if (a, b) not in best or best[(a, b)][3] / best[(a, b)][4] > length / vmax:
            best[(a, b)] = (eid, a, b, length, vmax)
    kept = list(best.values())
    jid = {j: i for i, j in enumerate(sorted({x for k in kept for x in k[1:3]} | set(node_junctions)))}
    days = len(day_speeds)
    speeds = np.empty((days, SLOTS_PER_DAY, len(kept)))
    for d, sp in enumerate(day_speeds):
        for e, k in enumerate(kept):
            speeds[d, :, e] = sp[k[0]]
    n = len(node_junctions)
    dist, tt, ef = core.road_tables(
        len(jid), [jid[k[1]] for k in kept], [jid[k[2]] for k in kept],
        [float(k[3]) for k in kept], [float(k[4]) for k in kept],
        np.ascontiguousarray(speeds).tobytes(), days, SLOTS_PER_DAY,
        [jid[j] for j in node_junctions], v_ref_kmh / 3.6, max(0, int(jobs)))
    shape = (days, SLOTS_PER_DAY, n, n)
    return (np.frombuffer(dist, dtype=np.float64).reshape(n, n).copy(),
            np.frombuffer(tt, dtype=np.float64).reshape(shape).copy(),
            np.frombuffer(ef, dtype=np.float64).reshape(shape).copy())


def spread_out(points, k: int, seed: int = 0):
    """Indices of k points chosen far apart (farthest-point sampling), so a
    long list of real charging stations becomes k well-spread ones."""
    xy = np.asarray(points, dtype=float)
    if len(xy) <= k:
        return list(range(len(xy)))
    rng = random.Random(seed)
    chosen = [rng.randrange(len(xy))]
    d = ((xy - xy[chosen[0]]) ** 2).sum(axis=1)
    while len(chosen) < k:
        i = int(np.argmax(d))
        chosen.append(i)
        d = np.minimum(d, ((xy - xy[i]) ** 2).sum(axis=1))
    return sorted(chosen)


def make_map(junctions, node_junctions, names, kinds, n_visit, seed):
    """Map JSON in km (relative to the depot), CITY_PARAMS van."""
    x0, y0 = junctions[node_junctions[0]]
    rng = random.Random(seed)
    nodes = [{"name": nm, "x": round((junctions[j][0] - x0) / 1000.0, 3),
              "y": round((junctions[j][1] - y0) / 1000.0, 3)}
             for j, nm in zip(node_junctions, names)]
    customers = [dict(c, demand=round(rng.uniform(5.0, 25.0), 1))
                 for c, k in zip(nodes, kinds) if k == "customer"]
    stations = [c for c, k in zip(nodes, kinds) if k == "station"]
    return {"depot": nodes[0], "customers": customers, "stations": stations,
            "visit_order": [c["name"] for c in rng.sample(customers, min(n_visit, len(customers)))],
            "price_seed": seed, "params": dict(CITY_PARAMS)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--net", required=True)
    p.add_argument("--days", nargs="+", required=True, help="edgeData files, one per day")
    p.add_argument("--customers", type=int, default=40)
    p.add_argument("--stations", type=int, default=8,
                   help="stations on the map: random junctions, or with --stations-file at "
                        "most this many real ones (well spread), topped up with random junctions "
                        "when the file has fewer")
    p.add_argument("--stations-file", default=None)
    p.add_argument("--jobs", type=int, default=1, help="processes for the per-slot path searches")
    p.add_argument("--backend", choices=["auto", "rust", "python"], default="auto",
                   help="path searches in Rust (threads) or networkx; auto = Rust when built")
    p.add_argument("--visit", type=int, default=15, help="visit order length in the map")
    p.add_argument("--depot", default=None, help="'x,y' in net coordinates (default: centre)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, help="output prefix (.npz and .json)")
    args = p.parse_args(argv)

    edges, junctions = read_net(args.net)
    # keep the largest strongly connected part, so every pair has a route
    g = nx.DiGraph([(a, b) for a, b, _, _ in edges.values()])
    core = max(nx.strongly_connected_components(g), key=len)
    edges = {k: e for k, e in edges.items() if e[0] in core and e[1] in core}
    junctions = {k: v for k, v in junctions.items() if k in core}

    rng = random.Random(args.seed)
    xy = np.array(list(junctions.values()))
    depot = (tuple(float(v) for v in args.depot.split(",")) if args.depot
             else tuple(xy.mean(axis=0)))
    pool = list(junctions)
    cust = rng.sample(pool, args.customers)
    if args.stations_file:
        with open(args.stations_file) as f:
            st = json.load(f)
        st = [st[i] for i in spread_out([(s["x"], s["y"]) for s in st], args.stations, args.seed)]
        st_j = snap([(s["x"], s["y"]) for s in st], junctions)
        st_names = [s.get("name", f"S{i + 1}") for i, s in enumerate(st)]
        # two stations snapped to one junction, or a station on a customer: keep one
        seen = set(cust)
        keep = [i for i, j in enumerate(st_j) if not (j in seen or seen.add(j))]
        st_j = [st_j[i] for i in keep]
        # unique names (OSM names repeat, e.g. "Tata Power")
        st_names = [f"S{k + 1} {st_names[i]}"[:24] for k, i in enumerate(keep)]
        extra = rng.sample([j for j in pool if j not in seen], max(0, args.stations - len(st_j)))
        st_j += extra
        st_names += [f"S{len(st_names) + i + 1}" for i in range(len(extra))]
    else:
        st_j = rng.sample([j for j in pool if j not in cust], args.stations)
        st_names = [f"S{i + 1}" for i in range(args.stations)]
    node_j = snap([depot], junctions) + cust + st_j
    names = ["Depot"] + [f"C{i + 1:02d}" for i in range(len(cust))] + st_names
    kinds = ["depot"] + ["customer"] * len(cust) + ["station"] * len(st_j)

    day_speeds = [read_edgedata(path, edges) for path in args.days]
    dist, tt, ef = build_tables(edges, junctions, day_speeds, node_j, CITY_PARAMS["speed"],
                                jobs=args.jobs, backend=args.backend)
    net = RoadNetwork(dist=dist, tt=tt, ef=ef, names=names)
    net.save(args.out + ".npz")
    spec = make_map(junctions, node_j, names, kinds, args.visit, args.seed)
    spec["network"] = os.path.basename(args.out) + ".npz"
    with open(args.out + ".json", "w") as f:
        json.dump(spec, f, indent=2)
    print(f"Wrote {args.out}.npz ({len(args.days)} days, {len(names)} nodes) and {args.out}.json")


if __name__ == "__main__":
    main()
