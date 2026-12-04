#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
P=${PYTHON:-python}
GPU=${GPU:-0}
STEP=${STEP:-3000}
source runs/gpu_guard.sh
wait_free "$GPU" 4
GS_MEMFRAC=0.10 CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   "$P" eval_endpoint.py --split test --runs "onset=runs/real_test_v6_$STEP"   --out runs/endpoint_test_v6.json > runs/endpoint_v6.log 2>&1
