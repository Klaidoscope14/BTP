#!/bin/bash
# Runs on the EC2 instance (as root, from user-data). Arguments: <bucket> <run-id>
# Trains the JOBS in parallel, evaluates them on the validation routes (for
# choosing) and the test routes with the exact optimum (for reporting), uploads
# results, then shuts down (the instance is launched with shutdown behaviour = terminate).
BUCKET=$1
RUN=$2
export HOME=/root
export PATH=/usr/local/bin:/root/.local/bin:/root/.cargo/bin:$PATH
S3=s3://$BUCKET/$RUN
LOG=/opt/run.log
exec > >(tee -a $LOG) 2>&1
shutdown -h +330 "hard time limit"          # failsafe: terminate after 5.5 h no matter what

status() { echo "$(date -u +%H:%M:%S) $*" | tee -a /opt/status.txt; aws s3 cp /opt/status.txt $S3/status.txt --quiet; }
SYNC_PID=""
finish() {
  set +e; trap - ERR                         # cleanup must never stop half-way (run 7 lost its logs)
  [ -n "$SYNC_PID" ] && kill $SYNC_PID 2>/dev/null
  status "uploading results"
  cd /opt/RL-Engine 2>/dev/null || cd /opt
  for name in "${!JOBS[@]}"; do
    [ -d models/experiments/$name ] && aws s3 sync models/experiments/$name $S3/models/$name --exclude "*_steps*" --quiet
  done
  aws s3 sync /opt/logs $S3/logs --quiet
  aws s3 cp $LOG $S3/run.log --quiet
  status "DONE ($1)"
  shutdown -h now
}
trap 'finish "script error at line $LINENO"' ERR
set -e

# Run 8 = run 7 again (run 7 stopped during setup); run 7 = rerun of run 6 (its models were lost to the failsafe), with the models
# uploaded right after training and every evaluation capped at 3 h.
# Run 6 (Track 3 retrain with one-day windows = v7w; Track 4 = v8 on synthetic
# traffic with lambda as an input; Track 5 = full density run). Earlier batches:
# see git history (run 1 = v5 seed check, run 2 = encoder variants, run 4 = Track 2
# controls, run 5 = v7).
COMMON="--map examples/city_large_map.json --steps 2000000 --tw-prob 0.5 --envs 8 --subproc --city"
CUR="--curriculum 10,20,30"
ENC="--station-encoder --max-stations 12 --station-range 3,10 --encoder deepsets --map-mix 0.5"
TRAF="--traffic synthetic --traffic-days 4"
declare -A JOBS=(
  [v7w_s1]="$CUR $ENC --physics-obs --seed 1"                         # v7 + one-day delivery windows
  [v7w_s2]="$CUR $ENC --physics-obs --seed 2"
  [v8_s1]="$CUR $ENC --physics-obs $TRAF --lambda-range 0,20 --seed 1" # v8: traffic + lambda input
  [v8_s2]="$CUR $ENC --physics-obs $TRAF --lambda-range 0,20 --seed 2"
  [v8_lam10_s1]="$CUR $ENC --physics-obs $TRAF --time-cost 10 --seed 1" # control: one fixed lambda
)
# model families -> which evaluation sets they get. Not trained here: v7_s2 (run 5,
# before the one-day windows) for the before/after comparison.
CITY_MODELS="v7w_s1 v7w_s2 v7_s2"
TRAFFIC_MODELS="v8_s1 v8_s2 v8_lam10_s1 v7w_s1"   # v7w_s1 = no traffic inputs (zero-shot)
declare -A EVAL_ONLY=(
  [v7_s2]=models/experiments/v7_s2
)
# city sets (no traffic): map lo hi episodes tw-prob; --city = one-day windows for every model
CITY_SETS=("15 20 100 0" "15 20 100 1" "25 30 50 0" "25 30 50 1")
CITY_NAMES="15-20 | 15-20+TW | 25-30 | 25-30+TW"
# traffic sets: lo hi episodes tw-prob lambda
TRAF_SETS=("20 25 50 0 0" "20 25 30 0 5" "20 25 30 0 10" "20 25 30 0 20" "20 25 30 1 10")
TRAF_NAMES="l=0 | l=5 | l=10 | l=20 | l=10+TW"
# random city maps (40 customers, routes of 20) with unseen station counts
GEN=(4 6 8 12)
GEN_ARGS="--city --nc 40 --nv 20 --episodes 50"
GEN_TRAF=(4 8 12)
GEN_TRAF_ARGS="--city --nc 40 --nv 20 --episodes 30 $TRAF --time-cost 10"
OMP_TRAIN=12

status "setup: installing python, rust + packages"
dnf install -y -q python3-pip tar gcc >/dev/null
python3 -m pip install -q uv
curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal
mkdir -p /opt/logs && cd /opt
aws s3 cp $S3/bundle.tgz . --quiet && tar xzf bundle.tgz 2>/dev/null
cd /opt/RL-Engine
uv venv --python 3.14 -q .venv
uv pip install -q --python .venv/bin/python -r requirements-lock.txt
uv pip install -q --python .venv/bin/python ./rust/evrp_core > /opt/logs/rust_build.txt 2>&1
status "rust solver built"
.venv/bin/python -m pytest tests -q -p no:cacheprovider > /opt/logs/pytest.txt 2>&1 || true   # a failed test is reported, not fatal
.venv/bin/python -c "import evrp_core, sb3_contrib, cv2, train, evaluate" >> /opt/logs/pytest.txt 2>&1
status "tests: $(grep -E "passed|failed" /opt/logs/pytest.txt | tail -1 | head -c 80); imports + rust solver ok"
aws s3 sync /opt/logs $S3/logs --quiet

# upload logs every minute while training runs
( while true; do aws s3 sync /opt/logs $S3/logs --quiet; aws s3 cp $LOG $S3/run.log --quiet; sleep 60; done ) &
SYNC_PID=$!

status "training ${#JOBS[@]} models"
for name in "${!JOBS[@]}"; do
  OMP_NUM_THREADS=$OMP_TRAIN MKL_NUM_THREADS=$OMP_TRAIN .venv/bin/python train.py $COMMON ${JOBS[$name]} --save-dir models/experiments/$name \
      > /opt/logs/train_$name.log 2>&1 &
done
set +e
while [ "$(pgrep -fc 'train.py')" -gt 0 ]; do sleep 30; done
set -e
for name in "${!JOBS[@]}"; do
  grep -q "Training complete" /opt/logs/train_$name.log && status "trained $name" || status "FAILED $name"
done
# upload the models now: evaluation can be slow, and the failsafe must never cost the models
for name in "${!JOBS[@]}"; do
  aws s3 sync models/experiments/$name $S3/models/$name --exclude "*_steps*" --quiet
done
status "models uploaded"

# val_*: validation routes (choose); test_* / gen_*: test routes with the exact optimum (report)
status "evaluating + density"
OPT="--optimal --solver-backend rust --optimal-time 300"
OPT_TRAF="--optimal --solver-backend rust --optimal-time 120 --solver-threads 4"   # lambda > 0 solves are the slow ones
declare -A MODELS=()
for name in "${!JOBS[@]}"; do MODELS[$name]=models/experiments/$name; done
for name in "${!EVAL_ONLY[@]}"; do MODELS[$name]=${EVAL_ONLY[$name]}; done
margs() { echo "--model ${MODELS[$1]}/ppo_evrp_final.zip --norm ${MODELS[$1]}/vec_normalize.pkl --jobs 4"; }
ok() { [ -f ${MODELS[$1]}/ppo_evrp_final.zip ]; }
set +e
PIDS=""
run() { OMP_NUM_THREADS=1 timeout 3h .venv/bin/python "$@" & PIDS="$PIDS $!"; }   # 3 h cap per evaluation
MAP="--map examples/city_large_map.json --random-orders --city"
for name in $CITY_MODELS; do
  ok $name || continue
  for i in 0 1 2 3; do
    read lo hi n tw <<< "${CITY_SETS[$i]}"
    S="$MAP --episodes $n --min-visit $lo --max-visit $hi --tw-prob $tw"
    [ -n "${JOBS[$name]}" ] && run evaluate.py $(margs $name) $S --validation > /opt/logs/val_city_${name}_$i.txt 2>&1
    run evaluate.py $(margs $name) $S $OPT > /opt/logs/test_city_${name}_$i.txt 2>&1
  done
  for ns in "${GEN[@]}"; do
    run evaluate.py $(margs $name) $GEN_ARGS --ns $ns $OPT > /opt/logs/gen_city_${name}_$ns.txt 2>&1
  done
done
for name in $TRAFFIC_MODELS; do
  ok $name || continue
  for i in 0 1 2 3 4; do
    read lo hi n tw lam <<< "${TRAF_SETS[$i]}"
    S="$MAP $TRAF --time-cost $lam --episodes $n --min-visit $lo --max-visit $hi --tw-prob $tw"
    [[ $name == v8* ]] && run evaluate.py $(margs $name) $S --validation > /opt/logs/val_traf_${name}_$i.txt 2>&1
    run evaluate.py $(margs $name) $S $OPT_TRAF > /opt/logs/test_traf_${name}_$i.txt 2>&1
  done
  for ns in "${GEN_TRAF[@]}"; do
    run evaluate.py $(margs $name) $GEN_TRAF_ARGS --ns $ns $OPT_TRAF > /opt/logs/gen_traf_${name}_$ns.txt 2>&1
  done
done
# Track 5: full density run (map size x stations, 30 routes of 15 stops per cell)
DEN="benchmarks/density.py --city --half-sizes 8,12,18 --stations 3,6,12 --visit 15 --episodes 30 --jobs 32 --optimal-time 180 --solver-backend rust"
if ok v7w_s1; then
  M="--model ${MODELS[v7w_s1]}/ppo_evrp_final.zip --norm ${MODELS[v7w_s1]}/vec_normalize.pkl"
  run $DEN $M --tw-prob 0 --out /opt/logs/density_v7w > /opt/logs/density_v7w.txt 2>&1
  run $DEN $M --tw-prob 1 --out /opt/logs/density_v7w_tw > /opt/logs/density_v7w_tw.txt 2>&1
fi
if ok v8_s1; then
  M="--model ${MODELS[v8_s1]}/ppo_evrp_final.zip --norm ${MODELS[v8_s1]}/vec_normalize.pkl"
  run $DEN $M --tw-prob 0 $TRAF --time-cost 10 --out /opt/logs/density_v8_traffic > /opt/logs/density_v8_traffic.txt 2>&1
fi
for p in $PIDS; do wait $p || true; done   # a failed evaluation must not end the run early
set -e

cell() {  # file method -> "cost (gap, ctrl gap)"; the gap columns exist only where the optimum was run
  local g=0; grep -q "Gap = extra cost" $1 2>/dev/null && g=1
  grep -m1 "$2" $1 2>/dev/null | awk -v g=$g '{for(i=1;i<=NF;i++) if($i=="$") {c=$(i+1); break}; print c (g ? " ("$(NF-1)", ctrl "$NF")" : "")}'
}
table() {  # title prefix nsets "gen list" models refmodel
  local title=$1 pre=$2 nsets=$3 gens=$4 models=$5 ref=$6
  echo "VALIDATION $title (PPO cost): model | sets 0..$((nsets-1))"
  for name in $models; do
    [ -f /opt/logs/val_${pre}_${name}_0.txt ] || continue
    row="$name |"; for ((i=0;i<nsets;i++)); do row="$row $(cell /opt/logs/val_${pre}_${name}_$i.txt 'PPO Agent') |"; done; echo "$row"
  done
  echo; echo "TEST $title (cost (gap, ctrl gap)): model | sets 0..$((nsets-1)) | gen $gens stations"
  for name in $models; do
    row="$name |"
    for ((i=0;i<nsets;i++)); do row="$row $(cell /opt/logs/test_${pre}_${name}_$i.txt 'PPO Agent') |"; done
    for ns in $gens; do row="$row $(cell /opt/logs/gen_${pre}_${name}_$ns.txt 'PPO Agent') |"; done
    echo "$row"
  done
  for method in "Optimal (exact)" "Smart Rule-Based" "Greedy Cheapest" "Charge When Forced"; do
    row="$method |"
    for ((i=0;i<nsets;i++)); do row="$row $(cell /opt/logs/test_${pre}_${ref}_$i.txt "$method") |"; done
    for ns in $gens; do row="$row $(cell /opt/logs/gen_${pre}_${ref}_$ns.txt "$method") |"; done
    echo "$row"
  done
  echo
}
{
  table "CITY ($CITY_NAMES)" city 4 "${GEN[*]}" "$CITY_MODELS" v7w_s1
  table "TRAFFIC ($TRAF_NAMES)" traf 5 "${GEN_TRAF[*]}" "$TRAFFIC_MODELS" v8_s1
  for d in density_v7w density_v7w_tw density_v8_traffic; do
    echo "== $d"; cat /opt/logs/$d.md 2>/dev/null || tail -5 /opt/logs/$d.txt; echo
  done
  echo "solver proof status:"; grep -H "proven optimality" /opt/logs/test_*.txt /opt/logs/gen_*.txt | sed 's#/opt/logs/##'
} > /opt/logs/summary.txt
cat /opt/logs/summary.txt
finish "ok"
