#!/usr/bin/env bash
# Backup demo on this laptop (no internet or cloud needed).
# Tests both trained models on 100 unseen test photos (20 per grade) and shows the accuracy. Takes about 2 minutes.
#   bash scripts/demo_local.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python
for f in runs/tiled_mil/best.pth runs/convnext_tiny_baseline/best.pth demo_pack/labels.csv; do
  [ -e "$f" ] || { echo "Missing $f. See docs/DEMO_RUNBOOK."; exit 1; }
done
$PY -m src.demo --checkpoint runs/tiled_mil/best.pth runs/convnext_tiny_baseline/best.pth \
   --csv demo_pack/labels.csv --images demo_pack/images --heatmaps 4 --workers 2 --out demo_out 2>&1 | grep -v -i warning
command -v open >/dev/null && open demo_out/heatmaps_mil.png
