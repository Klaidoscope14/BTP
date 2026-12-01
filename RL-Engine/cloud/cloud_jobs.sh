#!/bin/bash
# Runs on the EC2 instance (as root, from user-data). Arguments: <bucket> <run-id>
# Trains 8 models in parallel, validates them, uploads results, then shuts down
# (the instance is launched with shutdown behaviour = terminate).
BUCKET=$1
RUN=$2
export HOME=/root
export PATH=/usr/local/bin:/root/.local/bin:$PATH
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
  aws s3 sync models/experiments $S3/models --exclude "*_steps*" --quiet
  aws s3 sync /opt/logs $S3/logs --quiet
  aws s3 cp $LOG $S3/run.log --quiet
  status "DONE ($1)"
  shutdown -h now
}
trap 'finish "script error at line $LINENO"' ERR
set -e

status "setup: installing python + packages"
dnf install -y -q python3-pip tar >/dev/null
python3 -m pip install -q uv
mkdir -p /opt/logs && cd /opt
aws s3 cp $S3/bundle.tgz . --quiet && tar xzf bundle.tgz
cd /opt/RL-Engine
uv venv --python 3.14 -q .venv
uv pip install -q --python .venv/bin/python -r requirements-lock.txt
.venv/bin/python -m pytest tests -q -p no:cacheprovider > /opt/logs/pytest.txt 2>&1
.venv/bin/python -c "import sb3_contrib, cv2, train, evaluate" >> /opt/logs/pytest.txt 2>&1
status "tests: $(tail -1 /opt/logs/pytest.txt | head -c 80) imports ok"

# upload logs every minute while training runs
( while true; do aws s3 sync /opt/logs $S3/logs --quiet; aws s3 cp $LOG $S3/run.log --quiet; sleep 60; done ) &
SYNC_PID=$!

# Track 2 batch (run 2): shared station encoder. Earlier batches: see git history
# (run 1 = v5 seed check + warm starts).
COMMON="--map examples/large_map.json --steps 4000000 --tw-prob 0.5 --envs 8 --subproc"
CUR="--curriculum 5,15,30"
ENC="--station-encoder --max-stations 12 --station-range 3,10"
declare -A JOBS=(
  [enc_ds_s1]="$CUR $ENC --encoder deepsets --seed 1"
  [enc_ds_s2]="$CUR $ENC --encoder deepsets --seed 2"
  [enc_att_s1]="$CUR $ENC --encoder attention --seed 1"
  [enc_att_s2]="$CUR $ENC --encoder attention --seed 2"
  [enc_ds_known_s1]="$CUR $ENC --encoder deepsets --map-mix 0 --seed 1"
)
status "training ${#JOBS[@]} models"
for name in "${!JOBS[@]}"; do
  OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 .venv/bin/python train.py $COMMON ${JOBS[$name]} --save-dir models/experiments/$name \
      > /opt/logs/train_$name.log 2>&1 &
done
set +e
while [ "$(pgrep -fc 'train.py')" -gt 0 ]; do sleep 30; done
set -e
for name in "${!JOBS[@]}"; do
  grep -q "Training complete" /opt/logs/train_$name.log && status "trained $name" || status "FAILED $name"
done

status "validating"
VAL_PIDS=""
SETS=("sample_map.json 4 12 100 0" "sample_map.json 4 12 100 1" "large_map.json 25 30 50 0" "large_map.json 25 30 50 1")
for name in "${!JOBS[@]}"; do
  D=models/experiments/$name
  [ -f $D/ppo_evrp_final.zip ] || continue
  for i in 0 1 2 3; do
    read m lo hi n tw <<< "${SETS[$i]}"
    OMP_NUM_THREADS=4 .venv/bin/python evaluate.py --validation --model $D/ppo_evrp_final.zip --norm $D/vec_normalize.pkl \
        --map examples/$m --random-orders --episodes $n --min-visit $lo --max-visit $hi --tw-prob $tw \
        > /opt/logs/val_${name}_$i.txt 2>&1 &
    VAL_PIDS="$VAL_PIDS $!"
  done
done
# unseen station counts: random 40-customer maps, routes of 15 customers
GEN=(4 8 12)
for name in "${!JOBS[@]}"; do
  D=models/experiments/$name
  [ -f $D/ppo_evrp_final.zip ] || continue
  for ns in "${GEN[@]}"; do
    OMP_NUM_THREADS=4 .venv/bin/python evaluate.py --validation --model $D/ppo_evrp_final.zip --norm $D/vec_normalize.pkl \
        --nc 40 --ns $ns --nv 15 --episodes 50 > /opt/logs/gen_${name}_$ns.txt 2>&1 &
    VAL_PIDS="$VAL_PIDS $!"
  done
done
for p in $VAL_PIDS; do wait $p || true; done
{
  echo "model | short | short+TW | long | long+TW | 4 st | 8 st | 12 st"
  for name in $(echo "${!JOBS[@]}" | tr ' ' '\n' | sort); do
    row="$name |"
    for i in 0 1 2 3; do row="$row $(grep -m1 'PPO Agent' /opt/logs/val_${name}_$i.txt 2>/dev/null | awk '{print $4}')"; done
    for ns in "${GEN[@]}"; do row="$row $(grep -m1 'PPO Agent' /opt/logs/gen_${name}_$ns.txt 2>/dev/null | awk '{print $4}')"; done
    echo "$row"
  done
  any=$(echo "${!JOBS[@]}" | cut -d' ' -f1)
  row="smart rule-based |"
  for i in 0 1 2 3; do row="$row $(grep -m1 'Smart Rule' /opt/logs/val_${any}_$i.txt 2>/dev/null | awk '{print $4}')"; done
  for ns in "${GEN[@]}"; do row="$row $(grep -m1 'Smart Rule' /opt/logs/gen_${any}_$ns.txt 2>/dev/null | awk '{print $4}')"; done
  echo "$row"
} > /opt/logs/validation_summary.txt
cat /opt/logs/validation_summary.txt
finish "ok"
