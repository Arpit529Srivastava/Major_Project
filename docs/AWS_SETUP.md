# AWS setup guide

Goal: one GPU machine (EC2 `g5.xlarge`, NVIDIA A10G 24 GB) that trains the models, with data and
checkpoints kept in S3. Steps marked **(costs money)** create billable resources.

## 0. Log the AWS CLI in (on your laptop)

Credentials are personal: type them yourself, never paste them into code, chat or GitHub.

```bash
aws configure          # IAM user access key, or: aws configure sso
aws configure set region ap-south-1    # Mumbai; pick one region and use it everywhere
aws sts get-caller-identity            # confirms which account you are in
```

## 1. Check that g5 exists in your region and what your GPU quota is (free, read-only)

```bash
aws ec2 describe-instance-type-offerings --filters Name=instance-type,Values=g5.xlarge,g5.2xlarge \
  --query "InstanceTypeOfferings[].InstanceType"
aws service-quotas list-service-quotas --service-code ec2 \
  --query "Quotas[?contains(QuotaName, 'G and VT')].[QuotaName,Value]" --output table
```

`g5.xlarge` needs **4 vCPUs** of the "Running On-Demand G and VT instances" quota (8 for
`g5.2xlarge`). New accounts often have 0. If so, request more in the console:
Service Quotas > Amazon EC2 > "Running On-Demand G and VT instances" and
"All G and VT Spot Instance Requests" > Request increase to 8. Approval can take 1 to 2 days.

## 2. Budget alert (free)

Billing console > Budgets > Create budget > Monthly cost budget, with an email alert at 50% and 90%.

## 3. S3 bucket **(costs money, small: storage per GB-month)**

```bash
aws s3 mb s3://early-dr-<your-name>           # bucket names are global; pick a unique one
```

## 4. IAM role for the instance (free)

Console > IAM > Roles > Create role > AWS service: EC2 > attach a policy that allows
`s3:ListBucket`, `s3:GetObject`, `s3:PutObject` on your bucket only. Name it `early-dr-ec2`.
The instance then reaches S3 without any keys stored on it.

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
