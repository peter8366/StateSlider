#!/usr/bin/env bash
set -euo pipefail

# v6 = ONE renderer for coverage and multi-stage edits with the process-aware recipe:
#   first-order state error along the process curve (--state_tangent), commutator synchronisation on all data
#   (--sync_all --sync_residual), appearance stages from the process parser appended with p=.5 (--p_stage).
# Usage: GPU=<id> NAME=v6|v6ns PSTAGE=0.5|0 [RESUME=runs/student_<name>/last.pt LOG=<log>] bash runs/train_v6.sh
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P=${PYTHON:-python}
GPU=${GPU:-0}; NAME=${NAME:-v6_repro}; PSTAGE=${PSTAGE:-0.5}; LOG=${LOG:-runs/train_$NAME.log}
DATA=${STATESLIDER_DATA:-data}
TEACHER_DATA=${TEACHER_DATA:-$DATA/gs_teacher2,$DATA/gs_teacher}
RENDER_CASES=${RENDER_CASES:-$DATA/gs_render_cases,$DATA/gs_render_cases_pilot}
resume=()
if [[ -n "${RESUME:-}" ]]; then resume=(--resume "$RESUME"); fi

if ! "$P" - <<'PY'
import json, re, sys
src = open('synth/train_student.py').read()
para = re.findall(r"'([A-Z][^']+\.)'", src[src.index('PARA = {'):src.index('scores = {}')])
need = json.load(open('data/process_prompts.json'))[:max(json.load(open('data/process_prompts.json')).index(p) for p in para) + 1]
try: have = json.load(open('data/process_specs.json'))
except Exception: have = {}
sys.exit(0 if all(q in have for q in need) else 1)
PY
then
  echo "Missing process specifications. Run synth/process_parser.py first." >&2
  exit 1
fi
source runs/gpu_guard.sh; wait_free $GPU 24
CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$P" synth/train_student.py \
  --data "$TEACHER_DATA" \
  --render_data "$RENDER_CASES" \
  --out runs/student_$NAME --steps 3000 --accum 4 --val_every 500 --save_every 250 --memfrac 0.52 --min_cases 100 --min_clipdir 0.10 \
  --p_ident 0.1 --lam_state 1.0 --p_render 0.5 --render_edits gold,blue,moss,burn,frost --holdout rusty,polka --paraphrase \
  --lam_sync 1.0 --p_bw 0.6 --coverage_growth --state_tangent --sync_all --sync_residual --p_stage "$PSTAGE" "${resume[@]}" \
  > "$LOG" 2>&1
echo "Training complete. See $LOG."
