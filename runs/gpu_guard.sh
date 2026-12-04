# usage: source runs/gpu_guard.sh; wait_free <gpu> <GiB needed>
wait_free() {
  local gpu=$1 required=$(( ($2 + 4) * 1024 )) free
  while [[ "$gpu" == 0 && -f runs/NO_GPU0 ]]; do
    echo "[guard] GPU0 is reserved (runs/NO_GPU0), waiting"
    sleep 60
  done
  while true; do
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) || return 1
    if (( free >= required )); then return 0; fi
    echo "[guard] GPU$gpu has ${free} MiB free; waiting for ${required} MiB"
    sleep 60
  done
}
