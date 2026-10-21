# AWS setup guide

Goal: one GPU machine (EC2 `g5.xlarge`, NVIDIA A10G 24 GB) that trains the models, with data and
checkpoints kept in S3. Steps marked **(costs money)** create billable resources.

## 0. IAM user and CLI login (done on 21 Oct 2026)

Never use the root account for project work. Credentials are personal: type them yourself,
never paste them into code, chat or GitHub.

1. As root, once: `bash scripts/aws_iam_setup.sh` creates the `early-dr-team` group, the
   `early-dr-arpit` user and the `early-dr-ec2` instance role (all free).
2. In IAM (not IAM Identity Center): Users > early-dr-arpit > Security credentials > create an
   access key for the CLI; enable console access and MFA if you want console sign-in.
3. On the laptop:

```bash
aws configure --profile early-dr                       # key, secret, region ap-south-1, json
echo 'export AWS_PROFILE=early-dr' >> ~/.zshrc
echo 'export AWS_PAGER=""' >> ~/.zshrc && source ~/.zshrc
aws sts get-caller-identity                            # Arn must end in user/early-dr-arpit
```

Teammates: as root, run `bash scripts/aws_iam_setup.sh early-dr-<name>` to add a user to the same group.

## 1. Check that g5 exists in your region and what your GPU quota is (free, read-only)

```bash
aws ec2 describe-instance-type-offerings --filters Name=instance-type,Values=g5.xlarge,g5.2xlarge \
  --query "InstanceTypeOfferings[].InstanceType"
aws service-quotas list-service-quotas --service-code ec2 \
  --query "Quotas[?contains(QuotaName, 'G and VT')].[QuotaName,Value]" --output table
```

`g5.xlarge` needs **4 vCPUs** of the "Running On-Demand G and VT instances" quota (8 for
`g5.2xlarge`). New accounts often have 0. Request more (free; approval can take 1 to 2 days):

```bash
aws service-quotas request-service-quota-increase --service-code ec2 --quota-code L-DB2E81BA --desired-value 8
aws service-quotas request-service-quota-increase --service-code ec2 --quota-code L-3819A6DF --desired-value 8
aws service-quotas list-requested-service-quota-change-history --service-code ec2 \
  --query "RequestedQuotas[].[QuotaName,DesiredValue,Status]" --output table
```

Status on 21 Oct 2026: both requested (8 vCPUs, ap-south-1), PENDING.

## 2. Budget alert (free)

Billing console > Budgets > Create budget > Monthly cost budget, with an email alert at 50% and 90%.

## 3. S3 bucket **(costs money, small: storage per GB-month)**

```bash
aws s3 mb s3://early-dr-<your-name>           # bucket names are global; pick a unique one
```

## 4. IAM role for the instance (free, already created by aws_iam_setup.sh)

`early-dr-ec2` lets the instance read and write `early-dr-*` buckets and use Session Manager,
so no keys are stored on the instance. Bucket names must start with `early-dr-`.

## 5. Launch the GPU instance **(costs money: billed per second while running)**

Console > EC2 > Launch instance:
- AMI: search "Deep Learning OSS Nvidia Driver AMI GPU PyTorch" (Ubuntu 22.04). PyTorch and CUDA are preinstalled.
- Instance type: `g5.xlarge`
- Key pair: create one, keep the `.pem` file private
- Storage: 200 GB gp3
- Advanced > IAM instance profile: `early-dr-ec2`
- Optional, cheaper: Advanced > Purchasing option > Spot. Training resumes from `last.pth` if AWS stops it.

Check current prices on the EC2 pricing page for your region before launching.

## 6. Prepare the instance

```bash
ssh -i your-key.pem ubuntu@<public-ip>
git clone https://github.com/Arpit529Srivastava/Major_Project.git && cd Major_Project
source activate pytorch 2>/dev/null || true      # DLAMI conda env, if present
pip install -r requirements.txt
sudo apt-get install -y p7zip-full tmux
mkdir -p ~/.kaggle   # copy kaggle.json here with scp, then: chmod 600 ~/.kaggle/kaggle.json
```

First time only, download data on the instance and push it to S3 (fast inside AWS):

```bash
bash scripts/download_datasets.sh mmrdr aptos ddr messidor2
bash scripts/s3_data.sh push s3://early-dr-<your-name>
```

On every later instance: `bash scripts/s3_data.sh pull s3://early-dr-<your-name>`

## 7. Preprocess, split, train

```bash
python tests/smoke_test.py                                   # 2 to 3 minutes, checks the setup
python -m src.data.preprocess --config configs/mil.yaml --datasets mmrdr aptos ddr
python -m src.data.splits --config configs/base.yaml         # once; then commit splits/*.csv
tmux new -s train                                            # training survives SSH drops
python -m src.train --config configs/baseline_convnext_tiny.yaml --set s3_uri=s3://early-dr-<your-name>/runs
```

Detach from tmux with `Ctrl+b` then `d`; reattach with `tmux attach -t train`.

## 8. Stop paying when idle

```bash
aws ec2 stop-instances --instance-ids <id>       # disk is kept (small storage cost), GPU billing stops
```

Terminate the instance when the project is finished. Checkpoints live in S3, not on the instance.
