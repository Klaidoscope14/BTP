# Running experiments on AWS

Many training runs at once on one spot instance, so 8 runs take about as long as 1.
The instance installs everything (including the Rust exact solver), runs the tests,
trains, evaluates, uploads results to S3 and **terminates itself** (with a hard
time limit as a failsafe).

Two job scripts:
- `cloud_jobs.sh`: trains the `JOBS` table, then evaluates each model on the
  validation routes (for choosing) and on the test routes with the exact optimum
  (for reporting), and writes `logs/summary.txt`.
- `cloud_eval.sh`: evaluation only, for models that already exist (put them in
  the bundle and list them in its `MODELS` table); writes `logs/test_summary.txt`.

## One-time setup (already done for `btp-evrp-runs-65b699` in ap-south-1)
- a private S3 bucket (public access blocked)
- an IAM role + instance profile `btp-evrp-runner` that can read/write only that bucket

## Each run
1. Edit the `JOBS` table in `cloud_jobs.sh` (one line per model; each uses `--envs 8`),
   or the `MODELS` table in `cloud_eval.sh`.
2. Bundle the tracked code plus only the model files the run needs (an `--init-from`
   source, or the models to evaluate), without the Rust `target/` folder:
   ```bash
   { git ls-files RL-Engine | grep -v -E "^RL-Engine/(models|outputs)/"; ls RL-Engine/policies/*.py
     d=RL-Engine/models/experiments/v2_clamp     # repeat for each model the run needs
     printf "%s\n" $d/ppo_evrp_final.zip $d/vec_normalize.pkl $d/train_config.json; } > files.txt
   COPYFILE_DISABLE=1 tar czf bundle.tgz --no-xattrs -T files.txt
   aws s3 cp bundle.tgz s3://BUCKET/RUN/bundle.tgz
   aws s3 cp RL-Engine/cloud/cloud_jobs.sh s3://BUCKET/RUN/cloud_jobs.sh
   ```
   (For an evaluation-only run, upload `cloud_eval.sh` and replace `cloud_jobs.sh`
   with `cloud_eval.sh` in the user-data.)
3. Launch (Graviton, spot, terminate on shutdown, no SSH, no open ports):
   ```bash
   aws ec2 run-instances --region ap-south-1 --instance-type c8g.48xlarge \
     --image-id resolve:ssm:/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-arm64 \
     --iam-instance-profile Name=btp-evrp-runner \
     --instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}' \
     --instance-initiated-shutdown-behavior terminate --metadata-options HttpTokens=required \
     --block-device-mappings 'DeviceName=/dev/xvda,Ebs={VolumeSize=40,VolumeType=gp3}' \
     --user-data file://userdata.sh --tag-specifications 'ResourceType=instance,Tags=[{Key=Project,Value=BTP-EVRP}]'
   ```
   If a zone has no spot capacity, add `--subnet-id` for another zone, or use `c8g.24xlarge`
   (then set `OMP_NUM_THREADS=4` for training in `cloud_jobs.sh`).
4. Watch `s3://BUCKET/RUN/status.txt`; when it says `DONE`, pull the results:
   ```bash
   aws s3 sync s3://BUCKET/RUN/models RL-Engine/models/experiments
   aws s3 sync s3://BUCKET/RUN/logs RL-Engine/models/experiments/cloud_RUN_logs
   ```

## Measured (run 1, 1 Dec 2026)
c8g.48xlarge spot (192 vCPU, ~$1.45/h in Mumbai): 8 runs × 2M steps in 16 min, plus
~1.5 min setup and ~1 min validation — about $0.60. The same 8 runs locally take ~1.5 h.

Run 2 (1 Dec 2026, Track 2): 5 station-encoder models × 4M steps on c8g.48xlarge in
about 69 min (the encoder trains at ~1,000–1,250 steps/s), about $1.70.

Run 3 (evaluation only, `cloud_eval.sh`): 6 models × 8 test sets with the exact
optimum on c8g.24xlarge, about 3 min in total including setup (2 min of it
installing Python packages and building the Rust solver).

Both scripts build the Rust solver on the instance (rustup + `uv pip install
./rust/evrp_core`) and pass `--solver-backend rust`, so a failed build stops
the run instead of silently falling back to the slow Python solver.

Lessons: bundle with `--no-xattrs` (macOS tar otherwise fills the log with
warnings); use `opencv-python-headless` (servers have no display libraries), give each
run its own torch thread budget (`OMP_NUM_THREADS`), and never `wait` on the
background log-upload loop.
