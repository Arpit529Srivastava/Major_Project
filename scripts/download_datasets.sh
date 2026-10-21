#!/usr/bin/env bash
# Download the project datasets into one folder (default: ./data).
#
#   bash scripts/download_datasets.sh                 # everything that can be automated
#   bash scripts/download_datasets.sh mmrdr ddr       # only some datasets
#   DATA_ROOT=/mnt/data bash scripts/download_datasets.sh
#
# Needs: kaggle CLI with ~/.kaggle/kaggle.json, 7z (p7zip), unzip, python with huggingface_hub.
# IDRiD and Messidor-2 images need a manual login / request; this script prints the steps.
# See docs/DATASETS.md for the role, licence and source of each dataset.
set -uo pipefail

DATA_ROOT="${DATA_ROOT:-data}"
mkdir -p "$DATA_ROOT"
DATA_ROOT="$(cd "$DATA_ROOT" && pwd)"
WANTED="${*:-mmrdr aptos ddr idrid messidor2}"
# The copy used in the Kaggle notebooks (asthem014) is not public; this public mirror has the same split archive.
MMRDR_KAGGLE="${MMRDR_KAGGLE:-noorabdullah02/mmrdr-dataset}"
FAILED=()

need() { command -v "$1" >/dev/null 2>&1 || { echo "Missing tool: $1 ($2)"; return 1; }; }
want() { [[ " $WANTED " == *" $1 "* ]]; }
step() { echo; echo "=== $1 ==="; }

# ---------------------------------------------------------------- MMRDR (main training data)
if want mmrdr; then
  step "MMRDR (Kaggle: $MMRDR_KAGGLE), CFP part only"
  if [ -f "$DATA_ROOT/MMRDR/MMRDR-CFP/FP.csv" ]; then
    echo "Already present."
  elif need kaggle "pip install kaggle" && need 7z "sudo apt install p7zip-full / brew install p7zip"; then
    RAW="$DATA_ROOT/raw/mmrdr"; mkdir -p "$RAW"
    kaggle datasets download -d "$MMRDR_KAGGLE" -p "$RAW" --unzip \
      && first=$(ls "$RAW"/MMRDR.zip.001 2>/dev/null || find "$RAW" -name "*.zip.001" | head -1) \
      && [ -n "$first" ] \
      && 7z x "$first" "MMRDR-CFP/*" -o"$DATA_ROOT/MMRDR" -y >/dev/null \
      && echo "CFP extracted to $DATA_ROOT/MMRDR/MMRDR-CFP (raw archive kept in $RAW; delete it to save ~19 GB)" \
      || { echo "MMRDR download or extraction failed."; FAILED+=(mmrdr); }
  else FAILED+=(mmrdr); fi
fi

# ---------------------------------------------------------------- APTOS 2019 (external test)
if want aptos; then
  step "APTOS 2019 (Kaggle competition, accept the rules on the website first)"
  if [ -f "$DATA_ROOT/APTOS2019/train.csv" ]; then
    echo "Already present."
  elif need kaggle "pip install kaggle" && need unzip "unzip"; then
    mkdir -p "$DATA_ROOT/APTOS2019"
    kaggle competitions download -c aptos2019-blindness-detection -p "$DATA_ROOT/APTOS2019" \
      && unzip -q -o "$DATA_ROOT/APTOS2019/aptos2019-blindness-detection.zip" -d "$DATA_ROOT/APTOS2019" \
      && rm -f "$DATA_ROOT/APTOS2019/aptos2019-blindness-detection.zip" \
      || { echo "APTOS failed. Open https://www.kaggle.com/competitions/aptos2019-blindness-detection/rules,"
           echo "click 'I Understand and Accept', then run this again."; FAILED+=(aptos); }
  else FAILED+=(aptos); fi
fi

# ---------------------------------------------------------------- DDR (lesion masks + external test)
if want ddr; then
  step "DDR (Hugging Face mirror: ctmedtech/DDR-dataset; grading + lesion segmentation)"
  if [ -f "$DATA_ROOT/DDR/DR_grading/test.txt" ]; then
    echo "Already present."
  else
    python - "$DATA_ROOT/DDR" <<'PY' || FAILED+=(ddr)
import sys
from huggingface_hub import snapshot_download
snapshot_download("ctmedtech/DDR-dataset", repo_type="dataset", local_dir=sys.argv[1],
                  allow_patterns=["DR_grading/*", "lesion_segmentation/*", "README.md"])
print("DDR saved to", sys.argv[1])
PY
  fi
fi

# ---------------------------------------------------------------- IDRiD (manual: IEEE DataPort login)
if want idrid; then
  step "IDRiD (manual download, free IEEE DataPort account, licence CC BY 4.0)"
  if [ -d "$DATA_ROOT/IDRiD/B. Disease Grading" ]; then
    echo "Already present."
  else
    cat <<MSG
1. Log in at https://ieee-dataport.org/node/956
   (DOI 10.21227/H25W98) and download "A. Segmentation" and "B. Disease Grading".
2. Unzip both into: $DATA_ROOT/IDRiD/
   so that these exist:
     $DATA_ROOT/IDRiD/A. Segmentation/
     $DATA_ROOT/IDRiD/B. Disease Grading/2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv
3. Check that both label CSVs are present (some users report a missing grading CSV).
MSG
    FAILED+=(idrid-manual)
  fi
fi

# ---------------------------------------------------------------- Messidor-2 (manual: ADCIS request)
if want messidor2; then
  step "Messidor-2 (images: request from ADCIS; grades: Kaggle google-brain/messidor2-dr-grades)"
  mkdir -p "$DATA_ROOT/Messidor-2"
  if [ ! -f "$DATA_ROOT/Messidor-2/messidor_data.csv" ] && command -v kaggle >/dev/null 2>&1; then
    kaggle datasets download -d google-brain/messidor2-dr-grades -p "$DATA_ROOT/Messidor-2" --unzip \
      || echo "Could not fetch the grades file from Kaggle; download it by hand."
  fi
  if [ ! -d "$DATA_ROOT/Messidor-2/IMAGES" ]; then
    cat <<MSG
Images need a request: https://www.adcis.net/en/third-party/messidor2/
(research and teaching use only, no redistribution). When approved, put every image in:
  $DATA_ROOT/Messidor-2/IMAGES/
The adjudicated grades go in $DATA_ROOT/Messidor-2/messidor_data.csv
MSG
    FAILED+=(messidor2-manual)
  fi
fi

echo
echo "=== Summary ==="
for d in MMRDR/MMRDR-CFP/FP.csv APTOS2019/train.csv DDR/DR_grading/test.txt \
         "IDRiD/B. Disease Grading" Messidor-2/messidor_data.csv Messidor-2/IMAGES; do
  if [ -e "$DATA_ROOT/$d" ]; then echo "  OK       $d"; else echo "  missing  $d"; fi
done
if [ ${#FAILED[@]} -gt 0 ]; then echo "Needs attention: ${FAILED[*]}"; fi
echo
echo "Next: python -m src.data.preprocess --config configs/mil.yaml --set data.root=$DATA_ROOT --datasets mmrdr"
