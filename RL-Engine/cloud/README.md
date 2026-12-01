# Running experiments on AWS

Many training runs at once on one spot instance, so 8 runs take about as long as 1.
The instance installs everything, runs the smoke tests, trains, validates, uploads
results to S3 and **terminates itself** (with a hard 3-hour limit as a failsafe).

## One-time setup (already done for `btp-evrp-runs-65b699` in ap-south-1)
- a private S3 bucket (public access blocked)
- an IAM role + instance profile `btp-evrp-runner` that can read/write only that bucket

## Each run
1. Edit the `JOBS` table in `cloud_jobs.sh` (one line per model; each uses `--envs 8`).
2. Bundle the code (with the pinned `requirements-lock.txt` and any `--init-from` model):
   ```bash
   COPYFILE_DISABLE=1 tar czf bundle.tgz --exclude RL-Engine/.venv --exclude RL-Engine/outputs \
       --exclude "RL-Engine/models/archive" --exclude "RL-Engine/models/saved_weights" RL-Engine
   aws s3 cp bundle.tgz s3://BUCKET/RUN/bundle.tgz
   aws s3 cp RL-Engine/cloud/cloud_jobs.sh s3://BUCKET/RUN/cloud_jobs.sh
   ```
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
   ```

## Measured (run 1, 1 Dec 2026)
c8g.48xlarge spot (192 vCPU, ~$1.45/h in Mumbai): 8 runs × 2M steps in 16 min, plus
~1.5 min setup and ~1 min validation — about $0.60. The same 8 runs locally take ~1.5 h.

The cloud script does not build the Rust solver; `--optimal` there falls back to
the Python solver (fine for short routes). To use it on an instance, install a
Rust toolchain in the setup step and run `maturin develop --release` in
`rust/evrp_core` before the jobs.

Lessons: use `opencv-python-headless` (servers have no display libraries), give each
run its own torch thread budget (`OMP_NUM_THREADS`), and never `wait` on the
background log-upload loop.
