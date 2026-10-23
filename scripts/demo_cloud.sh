#!/usr/bin/env bash
# Cloud demo helper. Run from the laptop, one step at a time, while presenting.
#
#   bash scripts/demo_cloud.sh status     # is a GPU machine running? (free, read-only)
#   bash scripts/demo_cloud.sh start      # get a GPU machine, open the firewall for THIS laptop, copy the latest code
#   bash scripts/demo_cloud.sh gpu        # show the GPU on the machine
#   bash scripts/demo_cloud.sh data       # show the data, split and trained models on the machine
#   bash scripts/demo_cloud.sh quick      # test both models on 400 random unseen photos, shows accuracy
#   bash scripts/demo_cloud.sh full       # test on ALL 2,225 test photos (reproduces the report numbers)
#   bash scripts/demo_cloud.sh shell      # open a terminal on the machine
#   bash scripts/demo_cloud.sh stop       # STOP / delete the machine (stops the billing). Always do this at the end.
#
# 'start' first tries to restart our saved GPU machine (quick). AWS sometimes has no spare GPUs in that zone; then 'start'
# launches a fresh temporary GPU machine in another zone and loads the photos and models from S3 (takes about 5 minutes).
# The temporary machine is DELETED by 'stop'. Start about 10 minutes before you need it.
# The machine bills per second while running. 'start' also schedules an automatic shutdown after 3 hours.
set -uo pipefail

export AWS_PROFILE="${AWS_PROFILE:-early-dr}"
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-ap-south-1}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
STATE="$HERE/.demo_instance"                         # id of the temporary machine, when one exists
PERM="${DEMO_INSTANCE:-i-01b4e688117d67474}"         # early-dr-gpu (saved machine, g6e.xlarge, NVIDIA L40S)
SG="${DEMO_SG:-sg-05222ccf422828aea}"                # early-dr-ssh firewall group
KEY="${DEMO_KEY:-$HOME/.ssh/early-dr-key.pem}"
AMI="${DEMO_AMI:-ami-07cf7078f5892e2ef}"             # Deep Learning AMI (PyTorch, Ubuntu 24.04)
BUCKET="${DEMO_BUCKET:-early-dr-arpit-data}"
SSH_OPTS=(-i "$KEY" -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=8 -o ServerAliveInterval=15)
REMOTE_ENV='source /opt/pytorch/bin/activate 2>/dev/null; cd ~/Major_Project'

INSTANCE="$PERM"; [ -s "$STATE" ] && INSTANCE="$(cat "$STATE")"
is_temp() { [ -s "$STATE" ]; }
state() { aws ec2 describe-instances --instance-ids "$INSTANCE" --query 'Reservations[0].Instances[0].State.Name' --output text 2>/dev/null || echo "gone"; }
ip()    { aws ec2 describe-instances --instance-ids "$INSTANCE" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text; }
remote() { ssh "${SSH_OPTS[@]}" "ubuntu@$(ip)" "$@"; }
need_running() { [ "$(state)" = "running" ] || { echo "No GPU machine is running. Run:  bash scripts/demo_cloud.sh start"; exit 1; }; }
step() { printf '\n\033[1m== %s ==\033[0m\n' "$1"; }
die()  { echo "ERROR: $1"; exit 1; }

launch_fresh() {   # launch a temporary GPU machine in whichever zone has capacity
  local ud; ud="$(mktemp)"
  cat > "$ud" <<UD
#!/bin/bash
sudo -u ubuntu -H bash -lc '
  source /opt/pytorch/bin/activate
  pip install -q pandas scikit-learn pyyaml tqdm pillow
  mkdir -p ~/Major_Project/runs/tiled_mil ~/Major_Project/runs/convnext_tiny_baseline ~/Major_Project/splits ~/cache/mmrdr_1536
  aws s3 sync s3://$BUCKET/splits ~/Major_Project/splits --only-show-errors
  aws s3 cp s3://$BUCKET/runs/tiled_mil/best.pth ~/Major_Project/runs/tiled_mil/best.pth --only-show-errors
  aws s3 cp s3://$BUCKET/runs/convnext_tiny_baseline/best.pth ~/Major_Project/runs/convnext_tiny_baseline/best.pth --only-show-errors
  aws s3 sync s3://$BUCKET/cache/mmrdr_1536 ~/cache/mmrdr_1536 --exclude "tr*" --only-show-errors
  touch ~/BOOTSTRAP_DONE
'
UD
  for az in b c a; do
    local subnet; subnet="$(aws ec2 describe-subnets --filters "Name=availability-zone,Values=${AWS_DEFAULT_REGION}${az}" Name=default-for-az,Values=true --query 'Subnets[0].SubnetId' --output text 2>/dev/null)"
    [ -z "$subnet" ] || [ "$subnet" = "None" ] && continue
    for type in g6e.xlarge g5.xlarge g5.2xlarge; do
      printf '  trying %s in zone %s ... ' "$type" "${AWS_DEFAULT_REGION}${az}"
      local out
      out="$(aws ec2 run-instances --image-id "$AMI" --instance-type "$type" --key-name early-dr-key --security-group-ids "$SG" --subnet-id "$subnet" \
        --iam-instance-profile Name=early-dr-ec2 --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=100,VolumeType=gp3,DeleteOnTermination=true}' \
        --metadata-options HttpTokens=required --instance-initiated-shutdown-behavior terminate --user-data "file://$ud" \
        --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=early-dr-demo},{Key=project,Value=early-dr}]' \
        --query 'Instances[0].InstanceId' --output text 2>&1)"
      if [[ "$out" == i-* ]]; then echo "OK ($out)"; echo "$out" > "$STATE"; INSTANCE="$out"; rm -f "$ud"; return 0; fi
      echo "no capacity"
    done
  done
  rm -f "$ud"; return 1
}

fetch_and_open() {   # copy the heatmap pictures back and open them
  mkdir -p "$HERE/demo_out_cloud"
  scp "${SSH_OPTS[@]}" "ubuntu@$(ip):~/Major_Project/demo_out/heatmaps_*.png" "$HERE/demo_out_cloud/" 2>/dev/null \
    && { echo "Heatmaps copied to demo_out_cloud/"; command -v open >/dev/null && open "$HERE"/demo_out_cloud/heatmaps_mil.png; } || true
}

case "${1:-help}" in
  status)
    echo "saved GPU machine $PERM : $(aws ec2 describe-instances --instance-ids "$PERM" --query 'Reservations[0].Instances[0].State.Name' --output text)"
    is_temp && echo "temporary GPU machine $INSTANCE : $(state)"
    echo "(profile: $AWS_PROFILE, region: $AWS_DEFAULT_REGION)"; aws sts get-caller-identity --query Arn --output text ;;

  start)
    T0=$(date +%s)
    step "1/5 Getting a GPU machine"
    if is_temp && [ "$(state)" = "running" ]; then
      echo "temporary machine $INSTANCE is already running"
    else
      is_temp && rm -f "$STATE" && INSTANCE="$PERM"
      if [ "$(aws ec2 describe-instances --instance-ids "$PERM" --query 'Reservations[0].Instances[0].State.Name' --output text)" = "running" ]; then
        echo "saved machine is already running"
      elif out="$(aws ec2 start-instances --instance-ids "$PERM" 2>&1)"; then
        echo "restarting the saved machine ..."
      else
        echo "AWS has no spare capacity to restart the saved machine here. Launching a fresh temporary GPU machine instead:"
        launch_fresh || die "no GPU capacity in any zone right now. Wait 10 minutes and run start again, or use the laptop backup: bash scripts/demo_local.sh"
      fi
    fi
    aws ec2 wait instance-running --instance-ids "$INSTANCE" || die "the machine did not start"
    echo "running at $(ip)"
    step "2/5 Opening the firewall for this laptop only"
    MYIP="$(curl -s --max-time 10 https://checkip.amazonaws.com)"; echo "this laptop is $MYIP"
    aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 --cidr "$MYIP/32" >/dev/null 2>&1 \
      && echo "firewall rule added" || echo "firewall already allows this address"
    step "3/5 Waiting for the machine to accept connections"
    for _ in $(seq 1 50); do ssh "${SSH_OPTS[@]}" "ubuntu@$(ip)" true 2>/dev/null && break; sleep 6; done
    ssh "${SSH_OPTS[@]}" "ubuntu@$(ip)" 'echo connected as $(whoami)' || die "could not connect. Check your internet (try a phone hotspot), then run start again."
    if is_temp; then
      step "4/5 Loading the models and test photos from S3 (temporary machine, about 3 to 5 minutes)"
      for i in $(seq 1 90); do
        ssh "${SSH_OPTS[@]}" "ubuntu@$(ip)" 'test -f ~/BOOTSTRAP_DONE' 2>/dev/null && { echo "ready"; break; }
        printf '.'; sleep 8
      done; echo
      ssh "${SSH_OPTS[@]}" "ubuntu@$(ip)" 'test -f ~/BOOTSTRAP_DONE' || die "setup did not finish. Run: bash scripts/demo_cloud.sh shell  and check: tail /var/log/cloud-init-output.log"
    else
      step "4/5 Saved machine already has the data"
    fi
    step "5/5 Copying the latest code and setting an automatic 3-hour shutdown"
    ssh "${SSH_OPTS[@]}" "ubuntu@$(ip)" 'mkdir -p ~/Major_Project'
    rsync -az -e "ssh ${SSH_OPTS[*]}" "$HERE/src" "$HERE/scripts" "$HERE/configs" "ubuntu@$(ip):~/Major_Project/" && echo "code copied"
    ssh "${SSH_OPTS[@]}" "ubuntu@$(ip)" 'sudo shutdown -c >/dev/null 2>&1; sudo shutdown -h +180 >/dev/null 2>&1; echo "auto-shutdown set for 3 hours"'
    echo; echo "READY after $(( $(date +%s) - T0 )) seconds.  Public address: $(ip)   |   terminal on it:  bash scripts/demo_cloud.sh shell" ;;

  gpu)
    need_running; step "The GPU on the cloud machine"; remote 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; echo; nvidia-smi | head -15' ;;

  data)
    need_running; step "What is on the cloud machine"
    remote "$REMOTE_ENV; echo \"Cropped photos stored in S3 for the project: \$(aws s3 ls s3://$BUCKET/cache/mmrdr_1536/ | wc -l)\"; echo \"Photos loaded on this machine: \$(ls ~/cache/mmrdr_1536 | wc -l)\"; echo; echo 'Frozen split (photos per split):'; for s in train val test; do echo \"  \$s: \$(( \$(wc -l < splits/mmrdr_\$s.csv) - 1 ))\"; done; echo; echo 'Trained models:'; ls -lh runs/*/best.pth | awk '{print \"  \"\$9\"  \"\$5}'" ;;

  quick)
    need_running; step "Testing both models on 400 random unseen test photos (natural grade mix)"
    remote "$REMOTE_ENV; python -m src.demo --checkpoint runs/tiled_mil/best.pth runs/convnext_tiny_baseline/best.pth --split test --random 400 --heatmaps 4 --cache-dir \$HOME/cache --workers 4 --out demo_out 2>&1 | grep -v -i -E 'warning|pynvml'"
    fetch_and_open ;;

  full)
    need_running; step "Testing on ALL 2,225 test photos (reproduces the report)"
    remote "$REMOTE_ENV; python -m src.demo --checkpoint runs/tiled_mil/best.pth runs/convnext_tiny_baseline/best.pth --split test --per-grade 0 --heatmaps 4 --cache-dir \$HOME/cache --workers 4 --out demo_out 2>&1 | grep -v -i -E 'warning|pynvml'"
    fetch_and_open ;;

  shell)
    need_running; ssh "${SSH_OPTS[@]}" -t "ubuntu@$(ip)" "$REMOTE_ENV; exec bash -l" ;;

  stop)
    step "Stopping the GPU machine"
    if is_temp; then
      aws ec2 terminate-instances --instance-ids "$INSTANCE" >/dev/null && aws ec2 wait instance-terminated --instance-ids "$INSTANCE"
      rm -f "$STATE"; echo "Temporary machine deleted. Billing has stopped."
    else
      aws ec2 stop-instances --instance-ids "$PERM" >/dev/null && aws ec2 wait instance-stopped --instance-ids "$PERM"
      echo "Saved machine is now: stopped. Billing for the GPU has stopped."
    fi ;;

  *) sed -n '2,19p' "$0" ;;
esac
