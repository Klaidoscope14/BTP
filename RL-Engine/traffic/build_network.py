"""
OpenStreetMap -> SUMO road network for the city scenario (Track 4, phase 4).

Downloads (or reads) an OSM extract, converts it with netconvert, and lists
public charging stations found in it. Needs SUMO (`pip install eclipse-sumo`,
which puts netconvert on the PATH via SUMO_HOME) and internet for --bbox.

    # New Delhi, about 12 x 12 km around Connaught Place
    python traffic/build_network.py --bbox 77.15,28.57,77.27,28.68 --out traffic/delhi
    -> traffic/delhi.osm.xml, traffic/delhi.net.xml, traffic/delhi.stations.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

OVERPASS = "https://overpass-api.de/api/map?bbox="
NEW_DELHI_BBOX = "77.15,28.57,77.27,28.68"     # lon_min,lat_min,lon_max,lat_max


def download_osm(bbox: str, path: str) -> None:
    url = OVERPASS + urllib.parse.quote(bbox)
    with urllib.request.urlopen(url, timeout=600) as r, open(path, "wb") as f:
        shutil.copyfileobj(r, f)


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
    p.add_argument("--osm", default=None, help="use this .osm file instead of downloading")
    p.add_argument("--out", default=os.path.join("traffic", "delhi"))
    args = p.parse_args(argv)
    osm = args.osm or args.out + ".osm.xml"
    if not args.osm:
        download_osm(args.bbox, osm)
    net = args.out + ".net.xml"
    netconvert(osm, net)
    st = charging_stations(osm, net)
    with open(args.out + ".stations.json", "w") as f:
        json.dump(st, f, indent=2)
    print(f"Wrote {net} and {len(st)} charging stations to {args.out}.stations.json")


if __name__ == "__main__":
    main()
