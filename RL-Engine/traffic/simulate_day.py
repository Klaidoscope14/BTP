"""
Simulate days of city traffic in SUMO and record edge speeds (Track 4, phase 4).

For each day seed: random trips over 24 hours whose rate follows a daily
demand profile (morning and evening peaks, quiet nights; timing and size vary
by day), then a SUMO run that writes per-edge mean speeds every 15 minutes
(edgeData). build_tables.py turns those files into travel-time tables.

Needs SUMO (`pip install eclipse-sumo`; SUMO_HOME set). A 24-hour city day
takes minutes to an hour, so run it on AWS (one process per day).

    python traffic/simulate_day.py --net traffic/delhi.net.xml --days 6 --out traffic/delhi
    -> traffic/delhi.day0.edgedata.xml ... day5
"""

from __future__ import annotations

import argparse
import math
import os
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor


def demand_profile(seed: int):
    """Trips per hour, relative (24 values): peaks near 09:00 and 18:30."""
    rng = random.Random(seed)
    am, pm = 9.0 + rng.uniform(-0.6, 0.6), 18.5 + rng.uniform(-0.6, 0.6)
    a_am, a_pm = rng.uniform(1.6, 2.4), rng.uniform(1.8, 2.6)
    out = []
    for h in range(24):
        x = h + 0.5
        v = (0.15 + (0.6 if 7 <= h < 22 else 0.0)
             + a_am * math.exp(-0.5 * ((x - am) / 1.1) ** 2)
             + a_pm * math.exp(-0.5 * ((x - pm) / 1.3) ** 2))
        out.append(v)
    return out


def tools_dir() -> str:
    home = os.environ.get("SUMO_HOME")
    if not home:
        try:
            import sumo  # eclipse-sumo wheel
            home = sumo.SUMO_HOME
        except ImportError:
            raise SystemExit("SUMO not found: pip install eclipse-sumo or set SUMO_HOME")
    return os.path.join(home, "tools")


def simulate(net: str, out: str, day: int, peak_trips_per_hour: int) -> str:
    # absolute paths: randomTrips --validate hands them to duarouter, which resolved the
    # relative net path from another folder ("delhi.net.xml is not accessible", run 7)
    net, out = os.path.abspath(net), os.path.abspath(out)
    prof = demand_profile(1000 + day)
    peak = max(prof)
    trips = f"{out}.day{day}.trips.xml"
    parts = []
    for h, v in enumerate(prof):        # one batch of random trips per hour
        n = max(1, int(peak_trips_per_hour * v / peak))
        part = f"{out}.day{day}.h{h}.trips.xml"
        subprocess.run([sys.executable, os.path.join(tools_dir(), "randomTrips.py"),
                        "-n", net, "-o", part, "-b", str(h * 3600), "-e", str((h + 1) * 3600),
                        "-p", f"{3600.0 / n:.3f}", "--seed", str(day * 100 + h),
                        "--prefix", f"d{day}h{h}_", "--validate", "--fringe-factor", "5",
                        "--min-distance", "1000"], check=True, capture_output=True)
        parts.append(part)
    with open(trips, "w") as f:             # merge (each part is sorted by time)
        f.write("<routes>\n")
        for part in parts:
            body = open(part).read()
            start, end = body.find(">", body.find("<routes")) + 1, body.rfind("</routes>")
            f.write(body[start:end])
            os.remove(part)
        f.write("</routes>\n")
    add = f"{out}.day{day}.add.xml"
    edgedata = f"{out}.day{day}.edgedata.xml"
    with open(add, "w") as f:
        f.write(f'<additional><edgeData id="d{day}" period="900" file="{os.path.basename(edgedata)}"'
                f' excludeEmpty="true"/></additional>\n')
    subprocess.run(["sumo", "-n", net, "-r", trips, "-a", add, "-b", "0", "-e", "86400",
                    "--no-step-log", "--no-warnings", "--ignore-route-errors",
                    "--time-to-teleport", "300", "--threads", "1"], check=True,
                   cwd=os.path.dirname(os.path.abspath(add)) or ".")
    return edgedata


def main(argv=None):
    p = argparse.ArgumentParser(description="SUMO traffic days -> edgeData files")
    p.add_argument("--net", required=True)
    p.add_argument("--days", type=int, default=6)
    p.add_argument("--peak-trips", type=int, default=6000, help="trips per hour at the peak")
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=0, help="parallel days (0 = one per day)")
    args = p.parse_args(argv)
    jobs = args.jobs or args.days
    with ProcessPoolExecutor(jobs) as ex:
        files = list(ex.map(simulate, [args.net] * args.days, [args.out] * args.days,
                            range(args.days), [args.peak_trips] * args.days))
    print("Wrote", " ".join(files))


if __name__ == "__main__":
    main()
