#!/usr/bin/env bash
set -euo pipefail

# Direction benchmark with v6@STEP on the 32 held-out objects (moss family, explicit start locations), then compliance with
# the EXACT geometry (eval/dir_bench.py) and cross-view onset agreement (sync_metrics). Usage: GPU=<id> STEP=3000 bash runs/dir_bench_v6.sh
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P=${PYTHON:-python}
GPU=${GPU:-0}; STEP=${STEP:-3000}; H=$(cat data/gso_bench/heldout32.txt)
source runs/gpu_guard.sh
mkdir -p paper/results40
export CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BASELINE=${BASELINE:-runs/gso_v6_${STEP}}
RUNS="default=$BASELINE:front-up"
for d in left right bottom front topright; do
  I=$("$P" -c "import json; print(json.load(open('data/dir_instructions.json'))['$d'][0])"); G=$("$P" -c "import json; print(json.load(open('data/dir_instructions.json'))['$d'][1])")
  wait_free $GPU 20; "$P" synth/eval_student_gso.py --ckpt runs/student_v6/ckpt_$STEP.pt --out runs/gso_v6dir_${d}_${STEP} --gbench "${GSO_GROUPS:-data/gs2_test}" --n 40 --groups "$H" \
    --modes onset --onset_field process --stage_text --instruction "$I" --edits moss --memfrac 0.42 >> runs/dir_bench_v6_$STEP.log 2>&1
  CUDA_VISIBLE_DEVICES="" nice -n 10 "$P" eval/sync_metrics.py --pred runs/gso_v6dir_${d}_${STEP} --prefix onset --edits moss --out paper/results40/sync_v6dir_${d}_${STEP}.json > /dev/null 2>&1
  RUNS="$RUNS,$d=runs/gso_v6dir_${d}_${STEP}:$G,${d}_vs_default=$BASELINE:$G"
done
nice -n 10 "$P" eval/dir_bench.py --runs "$RUNS" --out paper/results40/dir_bench_v6_$STEP.json > runs/dir_bench_v6_${STEP}_metrics.log 2>&1
echo DIR_BENCH_V6_${STEP}_DONE
