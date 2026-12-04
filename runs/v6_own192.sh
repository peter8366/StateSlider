#!/usr/bin/env bash
# Run the eight paper edit families on the 32 held-out GSO groups.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
P=${PYTHON:-python}
GPU=${GPU:-0}
CKPT=${CKPT:-runs/student_v6/ckpt_3000.pt}
GSO_GROUPS=${GSO_GROUPS:-data/gs2_test}
GSO_RENDERS=${GSO_RENDERS:-${STATESLIDER_DATA:-data}/groupslide3d/bench}
OUT=${OUT:-runs/gso_v6_own}
LAYOUT=${LAYOUT:-runs/gso_v6own}
RESULTS=${RESULTS:-paper/results40/v6own}
heldout=data/gso_bench/heldout32.txt
groups=$(cat "$heldout")
edits=aged,moss,burn,frost,patina,peel,wet,stone

test -f "$CKPT" || { echo "Missing checkpoint: $CKPT" >&2; exit 1; }
test -f "$GSO_GROUPS/meta.json" || { echo "Missing GSO groups: $GSO_GROUPS/meta.json" >&2; exit 1; }
test -d "$GSO_RENDERS" || { echo "Missing GSO renders: $GSO_RENDERS" >&2; exit 1; }

source runs/gpu_guard.sh
export CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
offload=()
if [[ "${OFFLOAD:-0}" == 1 ]]; then offload=(--offload); fi
mkdir -p "$OUT" "$RESULTS"
wait_free "$GPU" "${MIN_FREE_GIB:-20}"
for spec in onset:aged,burn,patina,peel,wet,stone onset_cib:moss,frost; do
  "$P" synth/eval_student_gso.py --ckpt "$CKPT" --out "$OUT" --gbench "$GSO_GROUPS" \
    --groups "$groups" --n 100 --meta_prompts --onset_field process --stage_text \
    --memfrac "${MEMFRAC:-0.5}" --modes "${spec%%:*}" --edits "${spec#*:}" "${offload[@]}"
done

IFS=, read -r -a group_ids <<< "$groups"
IFS=, read -r -a edit_names <<< "$edits"
for group in "${group_ids[@]}"; do
  for edit in "${edit_names[@]}"; do
    mode=onset
    case $edit in moss|frost) mode=onset_cib ;; esac
    dest="$LAYOUT/$group/$edit"
    mkdir -p "$dest"
    for view in 0 1 2; do
      for level in 0 1 2 3 4; do
        image="$OUT/$group/$edit/${mode}_v${view}_u${level}.png"
        test -f "$image" || { echo "Missing prediction: $image" >&2; exit 1; }
        ln -sfn "$(realpath "$image")" "$dest/v6_p_v${view}_u${level}.png"
      done
    done
  done
done

"$P" eval/sync_metrics.py --bench "$GSO_RENDERS" --pred "$LAYOUT" --prefix v6_p \
  --edits "$edits" --groups_file "$heldout" --out "$RESULTS/sync_v6_p.json"
STATESLIDER_GSO_RENDERS="$GSO_RENDERS" "$P" eval/multistage_metrics.py --pred "$LAYOUT" --prefix v6_p \
  --edits "$edits" --groups_file "$heldout" --out "$RESULTS/ms_v6_p.json"
STATESLIDER_GSO_RENDERS="$GSO_RENDERS" "$P" eval/endpoint_gt.py --runs "v6_p=$LAYOUT:v6_p" \
  --edits "$edits" --groups_file "$heldout" --out "$RESULTS/end_v6_p.json"
"$P" eval/extra_metrics.py --layout "$LAYOUT" --bench "$GSO_GROUPS" --tags v6_p \
  --edits "$edits" --groups_file "$heldout" --noun object --memfrac "${METRIC_MEMFRAC:-0.25}" \
  --out "$RESULTS/xm_v6_p.json"
