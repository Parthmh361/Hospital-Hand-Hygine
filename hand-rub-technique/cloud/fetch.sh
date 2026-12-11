#!/bin/bash
# Bring the cloud-trained models and reports to this Mac. Nothing local is replaced: the cloud model is kept
# under its own name; put it in use with  python -m tools.models use <name>  after comparing.
set -euo pipefail
cd "$(dirname "$0")/.."; B=$(cat cloud/.state/bucket)
mkdir -p runs/cloud reports/cloud
aws s3 sync "s3://$B/runs" runs/cloud --only-show-errors --exclude "final/*"
aws s3 sync "s3://$B/reports" reports/cloud --only-show-errors
for d in runs/cloud/final_*; do [ -f "$d/card.json" ] && [ ! -e "runs/$(basename "$d")" ] && cp -R "$d" "runs/$(basename "$d")"; done
.venv/bin/python -m tools.models list | tail -20
