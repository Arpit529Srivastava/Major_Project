#!/usr/bin/env bash
# Move datasets between this machine and S3.
#   bash scripts/s3_data.sh push s3://my-bucket     # laptop or first instance -> S3
#   bash scripts/s3_data.sh pull s3://my-bucket     # new EC2 instance <- S3
# Only the extracted datasets and the cache are synced; raw Kaggle archives are skipped.
set -euo pipefail
MODE="${1:?push or pull}"; BUCKET="${2:?s3://bucket-name}"; DATA_ROOT="${DATA_ROOT:-data}"
case "$MODE" in
  push) aws s3 sync "$DATA_ROOT" "$BUCKET/data" --exclude "raw/*" --only-show-errors
        [ -d cache ] && aws s3 sync cache "$BUCKET/cache" --only-show-errors ;;
  pull) aws s3 sync "$BUCKET/data" "$DATA_ROOT" --only-show-errors
        aws s3 sync "$BUCKET/cache" cache --only-show-errors || true ;;
  *) echo "first argument must be push or pull"; exit 1 ;;
esac
echo "done: $MODE"
