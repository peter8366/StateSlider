#!/usr/bin/env bash
set -euo pipefail

# Real test photos (116 cases) with v6@STEP: process programs (moss/rust onsets, gold/blue uniform) + stage text, renderer
# from noise (onset) and composite-then-refine (onset_cib, growth edits), then evaluate.py metrics and Spread.
# Usage: GPU=<id> STEP=3000 bash runs/real_eval_v6.sh
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P=${PYTHON:-python}
GPU=${GPU:-0}; STEP=${STEP:-3000}; O=runs/real_test_v6_$STEP
export CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CKPT=${CKPT:-runs/student_v6/ckpt_$STEP.pt}
test -f "$CKPT" || { echo "Missing checkpoint: $CKPT" >&2; exit 1; }
source runs/gpu_guard.sh; wait_free $GPU 20                      # other users share these GPUs: check before loading
"$P" synth/eval_student_gso.py --ckpt "$CKPT" --out $O --gbench data/bench --split test --meta_prompts --n 100 \
  --modes onset --onset_field process --stage_text --edits gold,blue,aged,moss --memfrac 0.42 > runs/real_eval_v6_$STEP.log 2>&1 \
  || { echo REAL_EVAL_V6_${STEP}_FAILED_onset; exit 1; }
wait_free $GPU 20
"$P" synth/eval_student_gso.py --ckpt "$CKPT" --out $O --gbench data/bench --split test --meta_prompts --n 100 \
  --modes onset_cib --onset_field process --stage_text --edits aged,moss --memfrac 0.42 >> runs/real_eval_v6_$STEP.log 2>&1 \
  || { echo REAL_EVAL_V6_${STEP}_FAILED_cib; exit 1; }
for M in onset:v6 onset_cib:v6cib; do pre=${M%%:*}; name=${M##*:}; E=runs/real_test_${name}_${STEP}_eval; mkdir -p $E
  for g in "$O"/*/; do
    for e in gold blue moss aged; do
      d=$E/$(basename "$g")/$e
      [[ -f "$g$e/${pre}_v2_u4.png" ]] || continue
      mkdir -p "$d"
      for k in 0 1 2; do
        for u in 0 1 2 3 4; do
          ln -sfn "$(realpath "$g$e/${pre}_v${k}_u${u}.png")" "$d/${name}_v${k}_u${u}.png"
        done
      done
      echo '{}' > "$d/done.json"
    done
  done
  GS_MEMFRAC=0.10 nice -n 10 "$P" evaluate.py --run $E --methods $name --tag metrics > runs/real_eval_${name}_${STEP}_metrics.log 2>&1
done
nice -n 5 "$P" eval/real_spread.py --out runs/real_spread.json --methods ours_v6,ours_v6cib --v6-run "$O" > runs/real_spread_v6.log 2>&1
echo REAL_EVAL_V6_${STEP}_DONE
