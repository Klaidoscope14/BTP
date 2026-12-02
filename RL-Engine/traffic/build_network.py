"""
OpenStreetMap -> SUMO road network for the city scenario (Track 4, phase 4).

Downloads (or reads) an OSM extract, converts it with netconvert, and lists
public charging stations found in it. Needs SUMO (`pip install eclipse-sumo`,
which puts netconvert on the PATH via SUMO_HOME) and internet for --bbox.

The download asks Overpass for drivable roads and charging stations only, in
--tiles x --tiles pieces (one query for all of central Delhi times out with
HTTP 504), retrying each piece on several public servers with back-off, and
merges the pieces into one file without duplicate nodes or ways.

    # New Delhi, about 12 x 12 km around Connaught Place
    python traffic/build_network.py --bbox 77.15,28.57,77.27,28.68 --out traffic/delhi
    -> traffic/delhi.osm.xml, traffic/delhi.net.xml, traffic/delhi.stations.json
    # without Overpass: cut the box out of a regional extract (needs pyosmium)
    python traffic/build_network.py --pbf https://download.geofabrik.de/asia/india/northern-zone/northern-zone-latest.osm.pbf --out traffic/delhi
    # already downloaded pieces (merged first)
    python traffic/build_network.py --osm a.osm.xml b.osm.xml --out traffic/delhi
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

NEW_DELHI_BBOX = "77.15,28.57,77.27,28.68"     # lon_min,lat_min,lon_max,lat_max
OVERPASS_SERVERS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)
USER_AGENT = "evrp-research-client/1.0"        # Overpass refuses clients without one (406)
# roads a delivery van can use (footways, cycleways, tracks etc. are left out)
DRIVABLE = ("motorway|trunk|primary|secondary|tertiary|unclassified|residential|"
            "living_street|service|motorway_link|trunk_link|primary_link|"
            "secondary_link|tertiary_link")


def tile_bboxes(bbox: str, tiles: int) -> list:
    """Split 'lon_min,lat_min,lon_max,lat_max' into tiles x tiles boxes,
    returned in Overpass order (south, west, north, east)."""
    w, s, e, n = (float(v) for v in bbox.split(","))
    if not (w < e and s < n) or tiles < 1:
        raise ValueError(f"bad bbox {bbox!r} or tiles {tiles}")
    dx, dy = (e - w) / tiles, (n - s) / tiles
    return [(s + j * dy, w + i * dx, s + (j + 1) * dy, w + (i + 1) * dx)
            for j in range(tiles) for i in range(tiles)]


def overpass_query(box) -> str:
    """Drivable roads and charging stations in one (s, w, n, e) box, with every
    node of those ways (ways crossing the box edge come back whole)."""
    b = ",".join(f"{v:.6f}" for v in box)
    return (f'[out:xml][timeout:300];(way["highway"~"^({DRIVABLE})$"]({b});'
            f'node["amenity"="charging_station"]({b}););(._;>;);out body;')


def fetch(query: str, path: str, servers=OVERPASS_SERVERS, rounds: int = 3,
          wait: float = 30.0) -> str:
    """POST `query` to each server in turn until one returns OSM data with at
    least one way; `rounds` passes over the servers, waiting longer each round.
    Returns the server that answered."""
    data = urllib.parse.urlencode({"data": query}).encode()
    errors = []
    for r in range(rounds):
        for url in servers:
            try:
                req = urllib.request.Request(url, data=data, headers={
                    "User-Agent": USER_AGENT, "Accept": "*/*"})
                with urllib.request.urlopen(req, timeout=420) as resp, open(path, "wb") as f:
                    shutil.copyfileobj(resp, f)
                with open(path, "rb") as f:
                    if b"<way" in f.read():
                        return url
                errors.append(f"{url}: no ways in the answer")
            except Exception as exc:          # HTTP 429/504, timeouts, resets
                errors.append(f"{url}: {exc}")
        time.sleep(wait * (r + 1))
    raise RuntimeError("Overpass download failed: " + " | ".join(errors[-6:]))


def merge_osm(paths, out: str) -> dict:
    """Merge OSM XML files into `out`, keeping the first copy of every node,
    way and relation id; nodes are written before ways (netconvert expects
    that). Returns counts per element type."""
    seen = {"node": {}, "way": {}, "relation": {}}
    for p in paths:
        for el in ET.parse(p).getroot():
            if el.tag in seen and el.get("id") not in seen[el.tag]:
                seen[el.tag][el.get("id")] = el
    root = ET.Element("osm", version="0.6", generator="build_network.merge_osm")
    for tag in ("node", "way", "relation"):
        root.extend(seen[tag].values())
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    return {tag: len(v) for tag, v in seen.items()}


GEOFABRIK_NORTH_INDIA = ("https://download.geofabrik.de/asia/india/northern-zone/"
                         "northern-zone-latest.osm.pbf")      # ~215 MB, contains Delhi


def download_file(url: str, path: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=1800) as resp, open(path, "wb") as f:
        shutil.copyfileobj(resp, f, 1 << 20)


def extract_from_pbf(pbf: str, bbox: str, out: str, log=print) -> dict:
    """Cut `bbox` out of a regional .osm.pbf extract (Geofabrik) without any
    Overpass server: drivable roads with at least one node inside the box
    (kept whole, with all their nodes) and charging stations inside the box,
    written as OSM XML for netconvert. Needs pyosmium (`pip install osmium`);
    the filtering runs in its C++ core in three passes over the file."""
    import osmium
    w, s, e, n = (float(v) for v in bbox.split(","))
    drivable = set(DRIVABLE.split("|"))
    ways = {}
    for way in osmium.FileProcessor(pbf, osmium.osm.WAY).with_filter(
            osmium.filter.KeyFilter("highway")):
        tags = {t.k: t.v for t in way.tags}
        if tags.get("highway") in drivable:
            ways[way.id] = ([nd.ref for nd in way.nodes], tags)
    refs = {r for nodes, _ in ways.values() for r in nodes}
    loc = {}
    for node in osmium.FileProcessor(pbf, osmium.osm.NODE).with_filter(
            osmium.filter.IdFilter(refs)):
        if node.location.valid():
            loc[node.id] = (node.location.lat, node.location.lon)

    def inside(r):
        p = loc.get(r)
        return p is not None and s <= p[0] <= n and w <= p[1] <= e

    keep = {wid: v for wid, v in ways.items() if any(inside(r) for r in v[0])}
    stations = []
    for node in osmium.FileProcessor(pbf, osmium.osm.NODE).with_filter(
            osmium.filter.TagFilter(("amenity", "charging_station"))):
        if node.location.valid() and s <= node.location.lat <= n and w <= node.location.lon <= e:
            stations.append((node.id, node.location.lat, node.location.lon,
                             {t.k: t.v for t in node.tags}))
    root = ET.Element("osm", version="0.6", generator="build_network.extract_from_pbf")
    written = set()
    for nodes, _ in keep.values():
        for r in nodes:
            if r in loc and r not in written:
                written.add(r)
                ET.SubElement(root, "node", id=str(r), lat=f"{loc[r][0]:.7f}",
                              lon=f"{loc[r][1]:.7f}", version="1")
    for nid, lat, lon, tags in stations:
        if nid in written:
            continue
        el = ET.SubElement(root, "node", id=str(nid), lat=f"{lat:.7f}", lon=f"{lon:.7f}",
                           version="1")
        for k, v in tags.items():
            ET.SubElement(el, "tag", k=k, v=v)
    for wid, (nodes, tags) in keep.items():
        el = ET.SubElement(root, "way", id=str(wid), version="1")
        for r in nodes:
            if r in loc:
                ET.SubElement(el, "nd", ref=str(r))
        for k, v in tags.items():
            ET.SubElement(el, "tag", k=k, v=v)
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    counts = {"node": len(written) + len(stations), "way": len(keep), "station": len(stations)}
    log(f"merged: {counts['node']} nodes, {counts['way']} ways, "
        f"{counts['station']} charging stations (from {os.path.basename(pbf)})")
    return counts


def download_osm(bbox: str, path: str, tiles: int = 3, servers=OVERPASS_SERVERS,
                 log=print) -> dict:
    """Tiled download of `bbox` merged into `path` (see module docstring)."""
    parts = []
    for k, box in enumerate(tile_bboxes(bbox, tiles)):
        part = f"{path}.part{k}"
        t0 = time.time()
        url = fetch(overpass_query(box), part, servers)
        log(f"tile {k + 1}/{tiles * tiles}: {os.path.getsize(part) / 1e6:.1f} MB from "
            f"{url.split('/')[2]} in {time.time() - t0:.0f}s")
        parts.append(part)
    counts = merge_osm(parts, path)
    for part in parts:
        os.remove(part)
    log(f"merged: {counts['node']} nodes, {counts['way']} ways")
    return counts


def netconvert(osm: str, net: str) -> None:
    exe = shutil.which("netconvert")
    if exe is None:
        raise SystemExit("netconvert not found: pip install eclipse-sumo, then set SUMO_HOME")
    subprocess.run([
        exe, "--osm-files", osm, "--output-file", net,
        "--keep-edges.by-vclass", "passenger", "--remove-edges.isolated",
        "--geometry.remove", "--roundabouts.guess", "--ramps.guess",
        "--junctions.join", "--tls.guess-signals", "--tls.discard-simple",
        "--output.street-names", "--no-turnarounds",
    ], check=True)


def charging_stations(osm: str, net: str) -> list:
    """amenity=charging_station nodes, converted to net coordinates."""
    import sumolib  # from eclipse-sumo
    network = sumolib.net.readNet(net)
    out = []
    for node in ET.parse(osm).getroot().iter("node"):
        tags = {t.get("k"): t.get("v") for t in node.iter("tag")}
        if tags.get("amenity") == "charging_station":
            x, y = network.convertLonLat2XY(float(node.get("lon")), float(node.get("lat")))
            out.append({"name": tags.get("name", f"S{len(out) + 1}")[:24], "x": x, "y": y})
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="OSM -> SUMO network + charging stations")
    p.add_argument("--bbox", default=NEW_DELHI_BBOX, help="lon_min,lat_min,lon_max,lat_max")
    p.add_argument("--osm", nargs="+", default=None,
                   help="use these .osm files instead of downloading (several are merged)")
    p.add_argument("--tiles", type=int, default=3,
                   help="download in tiles x tiles pieces (smaller Overpass queries)")
    p.add_argument("--pbf", default=None,
                   help="cut the bbox out of this regional .osm.pbf (path or https URL, e.g. "
                        "the Geofabrik northern-zone extract) instead of asking Overpass; "
                        "falls back to Overpass tiles if that fails")
    p.add_argument("--out", default=os.path.join("traffic", "delhi"))
    args = p.parse_args(argv)
    osm = args.out + ".osm.xml"
    if args.pbf and not args.osm:
        try:
            pbf = args.pbf
            if pbf.startswith("https://"):
                pbf = args.out + ".region.osm.pbf"
                t0 = time.time()
                download_file(args.pbf, pbf)
                print(f"downloaded {os.path.getsize(pbf) / 1e6:.0f} MB in {time.time() - t0:.0f}s")
            extract_from_pbf(pbf, args.bbox, osm)
        except Exception as exc:
            print(f"pbf extract failed ({exc}); trying Overpass tiles")
            args.pbf = None
    if args.osm:
        if len(args.osm) == 1:
            osm = args.osm[0]
        else:
            merge_osm(args.osm, osm)
    elif not args.pbf:
        download_osm(args.bbox, osm, args.tiles)
    net = args.out + ".net.xml"
    netconvert(osm, net)
    st = charging_stations(osm, net)
    with open(args.out + ".stations.json", "w") as f:
        json.dump(st, f, indent=2)
    print(f"Wrote {net} and {len(st)} charging stations to {args.out}.stations.json")


if __name__ == "__main__":
    main()
