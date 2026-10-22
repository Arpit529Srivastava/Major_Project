#!/usr/bin/env bash
# Train and evaluate the ConvNeXt-Tiny baseline and the tiled MIL model, upload everything to S3,
# then shut the machine down (EC2 stops it). Run inside tmux on the GPU instance:
#   bash scripts/run_training.sh s3://early-dr-arpit-data
BUCKET="${1:?s3 bucket, e.g. s3://early-dr-arpit-data}"
COMMON="data.root=$HOME/data data.cache_dir=$HOME/cache data.num_workers=4 s3_uri=$BUCKET/runs"
source /opt/pytorch/bin/activate 2>/dev/null || true
cd "$(dirname "$0")/.."
mkdir -p runs logs

run_model() {   # name config extra-overrides...
  local name=$1 cfg=$2; shift 2
  echo "===== $name: train ($(date -u))"
  python -m src.train --config "$cfg" --set $COMMON run_name=$name "$@" 2>&1 | grep -v pynvml | tee "logs/$name.log"
  for target in "--split val" "--split test"; do
    echo "===== $name: evaluate $target"
    python -m src.evaluate --checkpoint "runs/$name/best.pth" $target --set data.num_workers=4 2>&1 \
      | grep -v pynvml | tee -a "logs/$name.log"
  done
  aws s3 sync "runs/$name" "$BUCKET/runs/$name" --only-show-errors
  aws s3 cp "logs/$name.log" "$BUCKET/logs/$name.log" --only-show-errors
}

run_model convnext_tiny_baseline configs/baseline_convnext_tiny.yaml
run_model tiled_mil configs/mil.yaml train.batch_size=8 train.grad_accum=2 model.grad_checkpointing=false

echo "===== all done ($(date -u)); shutting down"
aws s3 sync logs "$BUCKET/logs" --only-show-errors
sudo shutdown -h now
