#!/bin/bash
# Evaluation-only cloud job (no training). Runs on the EC2 instance from user-data.
# Arguments: <bucket> <run-id>
# Benchmarks v5 and the Track 2 station-encoder models on the TEST routes
# (seeds 3,000,000+), with the exact optimum from the Rust solver, uploads the
# logs and shuts down (the instance is launched with shutdown behaviour = terminate).
BUCKET=$1
RUN=$2
export HOME=/root
export PATH=/usr/local/bin:/root/.local/bin:/root/.cargo/bin:$PATH
S3=s3://$BUCKET/$RUN
LOG=/opt/run.log
exec > >(tee -a $LOG) 2>&1
shutdown -h +120 "hard time limit"          # failsafe: terminate after 2 h no matter what

status() { echo "$(date -u +%H:%M:%S) $*" | tee -a /opt/status.txt; aws s3 cp /opt/status.txt $S3/status.txt --quiet; }
SYNC_PID=""
finish() {
  [ -n "$SYNC_PID" ] && kill $SYNC_PID 2>/dev/null || true
  status "uploading results"
  aws s3 sync /opt/logs $S3/logs --quiet
  aws s3 cp $LOG $S3/run.log --quiet
  status "DONE ($1)"
  shutdown -h now
}
trap 'finish "script error at line $LINENO"' ERR
set -e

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
.venv/bin/python -c "import evrp_core, sb3_contrib, cv2, train, evaluate" >> /opt/logs/rust_build.txt 2>&1
.venv/bin/python -m pytest tests -q -p no:cacheprovider > /opt/logs/pytest.txt 2>&1
status "tests: $(tail -1 /opt/logs/pytest.txt | head -c 80) rust solver ok"

( while true; do aws s3 sync /opt/logs $S3/logs --quiet; aws s3 cp $LOG $S3/run.log --quiet; sleep 60; done ) &
SYNC_PID=$!

# models: v5 (current) + every Track 2 model (chosen later on validation, reported here)
declare -A MODELS=(
  [v5]=models/saved_weights
  [enc_ds_s1]=models/experiments/enc_ds_s1
  [enc_ds_s2]=models/experiments/enc_ds_s2
  [enc_ds_known_s1]=models/experiments/enc_ds_known_s1
  [enc_att_s1]=models/experiments/enc_att_s1
  [enc_att_s2]=models/experiments/enc_att_s2
)
# test sets of PLAN.md: map lo hi episodes tw-prob
SETS=("sample_map.json 4 12 100 0" "sample_map.json 4 12 100 1" "large_map.json 25 30 50 0" "large_map.json 25 30 50 1")
# random 40-customer maps, routes of 15: 6 stations (v5 can run there too) and unseen counts
GEN=(4 6 8 12)
OPT="--optimal --solver-backend rust --optimal-time 300 --jobs 4"

status "evaluating on test routes"
set +e
PIDS=""
for name in "${!MODELS[@]}"; do
  D=${MODELS[$name]}
  for i in 0 1 2 3; do
    read m lo hi n tw <<< "${SETS[$i]}"
    OMP_NUM_THREADS=1 .venv/bin/python evaluate.py --model $D/ppo_evrp_final.zip --norm $D/vec_normalize.pkl \
        --map examples/$m --random-orders --episodes $n --min-visit $lo --max-visit $hi --tw-prob $tw $OPT \
        > /opt/logs/test_${name}_$i.txt 2>&1 &
    PIDS="$PIDS $!"
  done
  for ns in "${GEN[@]}"; do
    [ "$name" = v5 ] && [ "$ns" != 6 ] && continue     # v5 has exactly 6 station slots
    OMP_NUM_THREADS=1 .venv/bin/python evaluate.py --model $D/ppo_evrp_final.zip --norm $D/vec_normalize.pkl \
        --nc 40 --ns $ns --nv 15 --episodes 50 $OPT > /opt/logs/gen_${name}_$ns.txt 2>&1 &
    PIDS="$PIDS $!"
  done
done
for p in $PIDS; do wait $p; done
set -e

# summary: PPO cost (gap) per set, then the optimum and smart rule-based from one run
cell() {  # file method -> "cost (gap)"
  grep -m1 "$2" $1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="$") {c=$(i+1); break}; print c" ("$NF")"}'
}
{
  echo "model | short | short+TW | long | long+TW | 4 st | 6 st | 8 st | 12 st   (cost (gap to optimum))"
  for name in $(echo "${!MODELS[@]}" | tr ' ' '\n' | sort); do
    row="$name |"
    for i in 0 1 2 3; do row="$row $(cell /opt/logs/test_${name}_$i.txt 'PPO Agent') |"; done
    for ns in "${GEN[@]}"; do row="$row $(cell /opt/logs/gen_${name}_$ns.txt 'PPO Agent') |"; done
    echo "$row"
  done
  for method in "Optimal (exact)" "Smart Rule-Based"; do
    row="$method |"
    for i in 0 1 2 3; do row="$row $(cell /opt/logs/test_enc_ds_s1_$i.txt "$method") |"; done
    for ns in "${GEN[@]}"; do row="$row $(cell /opt/logs/gen_enc_ds_s1_$ns.txt "$method") |"; done
    echo "$row"
  done
  echo; echo "solver proof status (episodes solved to proven optimality):"
  grep -H "proven optimality" /opt/logs/test_enc_ds_s1_*.txt /opt/logs/gen_enc_ds_s1_*.txt | sed 's#/opt/logs/##'
} > /opt/logs/test_summary.txt
cat /opt/logs/test_summary.txt
finish "ok"
