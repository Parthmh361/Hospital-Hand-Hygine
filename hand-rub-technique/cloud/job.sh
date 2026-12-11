#!/bin/bash
# Runs ON the EC2 instance (started by cloud/launch.sh). Downloads the public datasets, computes features with
# two image models, compares settings on validation data, trains the final model with the best one,
# calibrates it, and uploads everything to S3. The instance terminates itself when this ends, success or not.
set -uo pipefail
B="$1"
BACKBONES="vit_small_patch14_reg4_dinov2.lvd142m vit_base_patch14_reg4_dinov2.lvd142m"
SRC=pskus,metc,kaggle,jurmala
LOG=/var/tmp/handwash.log
exec > >(tee -a "$LOG") 2>&1
push_log() { aws s3 cp "$LOG" "s3://$B/log.txt" --only-show-errors || true; }
finish() { echo "$(date +%T) job ended"; [ -d "$W/runs" ] && aws s3 sync "$W/runs" "s3://$B/runs" --only-show-errors; \
           [ -d "$W/reports" ] && aws s3 sync "$W/reports" "s3://$B/reports" --only-show-errors; push_log; sudo shutdown -h now; }
trap finish EXIT
( while true; do sleep 120; push_log; done ) &

W=/opt/dlami/nvme/hh; mkdir -p "$W" 2>/dev/null || W=$HOME/hh; mkdir -p "$W"; cd "$W"
echo "$(date +%T) 1/7 code and environment"
aws s3 cp "s3://$B/code.tgz" - | tar xz
if [ -x /opt/pytorch/bin/python ]; then P=/opt/pytorch/bin/python         # the AMI's own PyTorch with CUDA
else python3 -m venv .venv && .venv/bin/pip install -q torch torchvision && P=.venv/bin/python; fi
$P -m pip install -q "timm==1.0.32" mediapipe opencv-python-headless scikit-learn aiohttp
$P -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print(torch.__version__, torch.cuda.get_device_name(0))"

echo "$(date +%T) 2/7 datasets (Zenodo, checksums verified; Kaggle sample from GitHub)"
$P tools/download.py 8 | tail -3
mkdir -p data/raw/kaggle6/extracted
curl -sSL -o data/raw/kaggle6/kaggle-dataset-6classes.tar https://github.com/atiselsts/data/raw/master/kaggle-dataset-6classes.tar
tar xf data/raw/kaggle6/kaggle-dataset-6classes.tar -C data/raw/kaggle6/extracted

echo "$(date +%T) 3/7 hand skeletons (Kaggle, METC)"
$P -m handwash.skeleton --sources kaggle,metc --workers $(( $(nproc) - 2 )) | tail -2

for BB in $BACKBONES; do
  echo "$(date +%T) 4/7 features with $BB"
  HANDWASH_BACKBONE=$BB $P -m handwash.extract --sources $SRC --views 2 | tail -2
  echo "$(date +%T) 5/7 settings compared on validation, $BB"
  HANDWASH_BACKBONE=$BB $P -m handwash.experiment --sources=$SRC base context | grep RESULT
  HANDWASH_BACKBONE=$BB $P -m handwash.experiment --sources=kaggle,metc base skel | grep RESULT
  push_log
done

echo "$(date +%T) 6/7 final model with the best image model and setting (chosen on validation only)"
read BB S < <($P - <<'PY'
import json
rows = [json.loads(l) for l in open("reports/experiments.jsonl") if '"sources": ["pskus", "metc", "kaggle", "jurmala"]' in l]
best = max(rows, key=lambda r: r["mean"])
print(best["backbone"], best["setting"])
PY
)
echo "chosen: $BB $S"
HANDWASH_BACKBONE=$BB $P -m handwash.train_final --setting $S --sources $SRC | grep -E "train videos|network|scoring|in use|Macro|Episodes|PASS"
echo "$(date +%T) 7/7 calibration"
HANDWASH_BACKBONE=$BB $P -m handwash.calibrate --name final --sources pskus,metc,kaggle | tail -12
