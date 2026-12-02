#!/bin/bash
# Track 4 phase 4 on EC2: New Delhi road network -> SUMO traffic days -> tables.
# Runs from user-data (as root). Arguments: <bucket> <run-id>
# Uploads traffic/delhi.{net.xml,stations.json,day*.edgedata.xml.gz} and the
# finished map examples/delhi_map.{json,npz}, then shuts down (the instance is
# launched with shutdown behaviour = terminate). Use an x86 instance (SUMO wheels).
BUCKET=$1
RUN=$2
PREV=$3                                   # optional: earlier run whose out/ has the network
export HOME=/root
export PATH=/usr/local/bin:/root/.local/bin:$PATH
S3=s3://$BUCKET/$RUN
LOG=/opt/run.log
exec > >(tee -a $LOG) 2>&1
shutdown -h +300 "hard time limit"          # failsafe: terminate after 5 h no matter what

status() { echo "$(date -u +%H:%M:%S) $*" | tee -a /opt/status.txt; aws s3 cp /opt/status.txt $S3/status.txt --quiet; }
SYNC_PID=""
finish() {
  set +e; trap - ERR
  [ -n "$SYNC_PID" ] && kill $SYNC_PID 2>/dev/null
  status "uploading results"
  cd /opt/RL-Engine 2>/dev/null || cd /opt
  gzip -kf traffic/delhi.day*.edgedata.xml 2>/dev/null || true
  for f in traffic/delhi.net.xml traffic/delhi.stations.json traffic/delhi.day*.edgedata.xml.gz \
           examples/delhi_map.json examples/delhi_map.npz; do
    [ -f $f ] && aws s3 cp $f $S3/out/$f --quiet
  done
  aws s3 sync /opt/logs $S3/logs --quiet
  aws s3 cp $LOG $S3/run.log --quiet
  status "DONE ($1)"
  shutdown -h now
  exit 0
}
trap 'finish "script error at line $LINENO"' ERR
set -e

# New Delhi, about 12 x 12 km around Connaught Place (traffic/build_network.py NEW_DELHI_BBOX)
BBOX="77.15,28.57,77.27,28.68"          # lon_min,lat_min,lon_max,lat_max
DAYS=6
NJOBS=$(nproc)

status "setup: installing python + packages + SUMO"
dnf install -y -q python3-pip tar gcc gzip >/dev/null
python3 -m pip install -q uv
mkdir -p /opt/logs && cd /opt
aws s3 cp $S3/bundle.tgz . --quiet && tar xzf bundle.tgz 2>/dev/null
cd /opt/RL-Engine
uv venv --python 3.14 -q .venv
uv pip install -q --python .venv/bin/python -r requirements-lock.txt
uv pip install -q --python .venv/bin/python eclipse-sumo sumolib osmium pyproj > /opt/logs/sumo_install.txt 2>&1
export PATH=/opt/RL-Engine/.venv/bin:$PATH
export SUMO_HOME=$(python -c "import sumo; print(sumo.SUMO_HOME)")
# the SUMO wheel leaves out the X11/GL libraries manylinux allows; Amazon Linux lacks them
for pkg in libatomic libX11 libXext libXrender libICE libSM libXft libXi libXcursor libXinerama libXrandr \
           libglvnd-glx libglvnd-opengl mesa-libGL mesa-libGLU fontconfig freetype; do
  dnf install -y -q $pkg >/dev/null 2>&1 || echo "no package $pkg" >> /opt/logs/sumo_install.txt
done
missing=$(for b in sumo netconvert duarouter; do ldd $SUMO_HOME/bin/$b | grep "not found"; done | sort -u)
if [ -n "$missing" ]; then
  echo "$missing" >> /opt/logs/sumo_install.txt
  status "FAILED: SUMO libraries missing: $(echo $missing | head -c 200)"; finish "sumo libs"
fi
sumo --version 2>&1 | head -1 | tee -a /opt/logs/sumo_install.txt
status "SUMO ready: $(sumo --version 2>&1 | head -1)"

( while true; do aws s3 sync /opt/logs $S3/logs --quiet; aws s3 cp $LOG $S3/run.log --quiet; sleep 60; done ) &
SYNC_PID=$!

# drivable roads + charging stations: cut out of Geofabrik's Northern India
# extract (~215 MB, pyosmium), so no Overpass server is needed (they answered
# HTTP 504 even for 4 km tiles); Overpass 3x3 tiles remain the fallback
PBF="https://download.geofabrik.de/asia/india/northern-zone/northern-zone-latest.osm.pbf"
if [ -n "$PREV" ] && aws s3 cp s3://$BUCKET/$PREV/out/traffic/delhi.net.xml traffic/delhi.net.xml --quiet \
   && aws s3 cp s3://$BUCKET/$PREV/out/traffic/delhi.stations.json traffic/delhi.stations.json --quiet; then
  status "network: reused from $PREV ($(du -h traffic/delhi.net.xml | cut -f1), $(python -c "import json;print(len(json.load(open('traffic/delhi.stations.json'))))") stations)"
else
status "OSM: Geofabrik extract -> Delhi box (fallback: Overpass tiles) + netconvert"
python -u traffic/build_network.py --bbox $BBOX --pbf $PBF --tiles 3 --out traffic/delhi > /opt/logs/build_network.txt 2>&1 \
  || { status "FAILED: $(grep -E 'failed|Error' /opt/logs/build_network.txt | tail -1 | head -c 160)"; finish "osm/netconvert failed"; }
status "OSM: $(grep -E '^merged' /opt/logs/build_network.txt | head -c 110), $(du -h traffic/delhi.osm.xml | cut -f1)"
status "network: $(tail -1 /opt/logs/build_network.txt | head -c 100)"
fi

status "simulating $DAYS traffic days in parallel"
python -u traffic/simulate_day.py --net traffic/delhi.net.xml --days $DAYS --out traffic/delhi \
    > /opt/logs/simulate_day.txt 2>&1
status "simulated: $(ls traffic/delhi.day*.edgedata.xml | wc -l) days"

status "building tables ($NJOBS processes)"
python -u traffic/build_tables.py --net traffic/delhi.net.xml --days traffic/delhi.day*.edgedata.xml \
    --customers 40 --stations 8 --stations-file traffic/delhi.stations.json --visit 15 \
    --jobs $NJOBS --out examples/delhi_map > /opt/logs/build_tables.txt 2>&1
status "tables: $(tail -1 /opt/logs/build_tables.txt | head -c 120)"

# sanity check: the map loads, rush hour is slower than night, masked play finishes
python - > /opt/logs/sanity.txt 2>&1 <<'EOF'
import numpy as np
from utils.world import load_world
from envs.evrp_env import EVRPEnv
w = load_world("examples/delhi_map.json")
net = w.network
print(f"{w.num_customers} customers, {w.num_stations} stations, {net.days} days, "
      f"road km {w.distance_matrix.max():.1f} max")
ratio = np.mean([net.with_day(d).travel_time(1, 2, 9.0) / net.with_day(d).travel_time(1, 2, 3.0)
                 for d in range(net.days)])
print(f"leg C01->C02: 09:00 / 03:00 travel time = {ratio:.2f}")
tt = net.tt[:, :, 1:, 1:]
print(f"mean speed over all pairs: night {np.mean(w.distance_matrix[1:,1:].sum() / tt[:, 12].sum(axis=(1,2))):.1f} km/h, "
      f"09:00 {np.mean(w.distance_matrix[1:,1:].sum() / tt[:, 36].sum(axis=(1,2))):.1f} km/h")
for ep in range(5):
    env = EVRPEnv(fixed_world=w, randomize_order=True, visit_range=(15, 20), world_seed_pool=[ep], traffic="map")
    env.reset(); done = False
    while not done:
        _, _, done, _, info = env.step(int(np.flatnonzero(env.action_masks())[0]))
    print(f"episode {ep}: dead={bool(info.get('dead'))} cost ${info.get('total_cost', float('nan')):.2f} "
          f"hours {info.get('route_hours', float('nan')):.2f}")
EOF
status "sanity: $(tail -1 /opt/logs/sanity.txt | head -c 100)"
finish "ok"
