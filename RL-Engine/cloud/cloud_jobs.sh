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
shutdown -h +180 "hard time limit"          # failsafe: terminate after 3 h no matter what

status() { echo "$(date -u +%H:%M:%S) $*" | tee -a /opt/status.txt; aws s3 cp /opt/status.txt $S3/status.txt --quiet; }
SYNC_PID=""
finish() {
  [ -n "$SYNC_PID" ] && kill $SYNC_PID 2>/dev/null || true
  status "uploading results"
  cd /opt/RL-Engine
  for name in "${!JOBS[@]}"; do
    aws s3 sync models/experiments/$name $S3/models/$name --exclude "*_steps*" --quiet
  done
  aws s3 sync /opt/logs $S3/logs --quiet
  aws s3 cp $LOG $S3/run.log --quiet
  status "DONE ($1)"
  shutdown -h now
}
trap 'finish "script error at line $LINENO"' ERR
set -e

# Run 5 (Track 3: v7 in realistic city units). Earlier batches: see git history
# (run 1 = v5 seed check, run 2 = station encoder variants, run 4 = Track 2 controls).
COMMON="--map examples/city_large_map.json --steps 2000000 --tw-prob 0.5 --envs 8 --subproc --city"
CUR="--curriculum 10,20,30"
ENC="--station-encoder --max-stations 12 --station-range 3,10 --encoder deepsets"
declare -A JOBS=(
  [v7_s1]="$CUR $ENC --physics-obs --map-mix 0.5 --seed 1"     # v7: physics inputs, city + random city maps
  [v7_s2]="$CUR $ENC --physics-obs --map-mix 0.5 --seed 2"
  [v7_known_s1]="$CUR $ENC --physics-obs --map-mix 0 --seed 1" # v7 on the known city map only
  [v6city_s1]="$CUR $ENC --map-mix 0.5 --seed 1"               # control: city training, no physics inputs
)
# evaluated too, not trained: v6 as shipped (zero-shot on the city scale)
declare -A EVAL_ONLY=(
  [v6]=models/saved_weights
)
# evaluation sets: map lo hi episodes tw-prob (city routes need >= ~15 stops to charge)
SETS=("city_large_map.json 15 20 100 0" "city_large_map.json 15 20 100 1"
      "city_large_map.json 25 30 50 0" "city_large_map.json 25 30 50 1")
SET_NAMES="15-20 | 15-20+TW | 25-30 | 25-30+TW"
# random city maps (40 customers, routes of 20) with unseen station counts
GEN=(4 6 8 12)
GEN_ARGS="--city --nc 40 --nv 20 --episodes 50"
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
.venv/bin/python -m pytest tests -q -p no:cacheprovider > /opt/logs/pytest.txt 2>&1
.venv/bin/python -c "import evrp_core, sb3_contrib, cv2, train, evaluate" >> /opt/logs/pytest.txt 2>&1
status "tests: $(tail -1 /opt/logs/pytest.txt | head -c 80) imports + rust solver ok"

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

# val_*: validation routes (choose); test_* / gen_*: test routes with the exact optimum (report)
status "evaluating"
OPT="--optimal --solver-backend rust --optimal-time 300"
declare -A MODELS=()
for name in "${!JOBS[@]}"; do MODELS[$name]=models/experiments/$name; done
for name in "${!EVAL_ONLY[@]}"; do MODELS[$name]=${EVAL_ONLY[$name]}; done
set +e
PIDS=""
for name in "${!MODELS[@]}"; do
  D=${MODELS[$name]}
  [ -f $D/ppo_evrp_final.zip ] || continue
  M="--model $D/ppo_evrp_final.zip --norm $D/vec_normalize.pkl --jobs 4"
  for i in 0 1 2 3; do
    read m lo hi n tw <<< "${SETS[$i]}"
    S="--map examples/$m --random-orders --episodes $n --min-visit $lo --max-visit $hi --tw-prob $tw"
    OMP_NUM_THREADS=1 .venv/bin/python evaluate.py $M $S --validation > /opt/logs/val_${name}_$i.txt 2>&1 &
    PIDS="$PIDS $!"
    OMP_NUM_THREADS=1 .venv/bin/python evaluate.py $M $S $OPT > /opt/logs/test_${name}_$i.txt 2>&1 &
    PIDS="$PIDS $!"
  done
  for ns in "${GEN[@]}"; do
    grep -q '"station_encoder": true' $D/train_config.json || [ "$ns" = 6 ] || continue   # fixed-slot models: 6 stations only
    OMP_NUM_THREADS=1 .venv/bin/python evaluate.py $M $GEN_ARGS --ns $ns $OPT \
        > /opt/logs/gen_${name}_$ns.txt 2>&1 &
    PIDS="$PIDS $!"
  done
done
for p in $PIDS; do wait $p; done
set -e

cell() {  # file method -> "cost (gap)"; the gap column exists only where the optimum was run
  local g=0; grep -q "Gap = extra cost" $1 2>/dev/null && g=1
  grep -m1 "$2" $1 2>/dev/null | awk -v g=$g '{for(i=1;i<=NF;i++) if($i=="$") {c=$(i+1); break}; print c (g ? " ("$(NF-1)", ctrl "$NF")" : "")}'
}
{
  echo "VALIDATION (cost): model | $SET_NAMES"
  for name in $(echo "${!MODELS[@]}" | tr ' ' '\n' | sort); do
    row="$name |"; for i in 0 1 2 3; do row="$row $(cell /opt/logs/val_${name}_$i.txt 'PPO Agent') |"; done; echo "$row"
  done
  echo; echo "TEST (cost (gap, ctrl gap)): model | $SET_NAMES | ${GEN[*]} stations"
  for name in $(echo "${!MODELS[@]}" | tr ' ' '\n' | sort); do
    row="$name |"
    for i in 0 1 2 3; do row="$row $(cell /opt/logs/test_${name}_$i.txt 'PPO Agent') |"; done
    for ns in "${GEN[@]}"; do row="$row $(cell /opt/logs/gen_${name}_$ns.txt 'PPO Agent') |"; done
    echo "$row"
  done
  any=$(echo "${!JOBS[@]}" | cut -d' ' -f1)
  for method in "Optimal (exact)" "Smart Rule-Based" "Greedy Cheapest"; do
    row="$method |"
    for i in 0 1 2 3; do row="$row $(cell /opt/logs/test_${any}_$i.txt "$method") |"; done
    for ns in "${GEN[@]}"; do row="$row $(cell /opt/logs/gen_${any}_$ns.txt "$method") |"; done
    echo "$row"
  done
  echo; echo "solver proof status:"; grep -H "proven optimality" /opt/logs/test_*.txt /opt/logs/gen_*.txt | sed 's#/opt/logs/##'
} > /opt/logs/summary.txt
cat /opt/logs/summary.txt
finish "ok"
