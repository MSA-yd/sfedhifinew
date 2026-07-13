#!/bin/bash
# Wait for Non-IID FL checkpoints, then run unlearning ablation sweep.
#
# Usage:
#   bash scripts/wait_and_run_noiid_unlearn.sh [GPU_ID]

GPU_ID=${1:-0}
ALPHAS=(0.3 0.5 0.7)
POLL_SEC=300
MAX_WAIT_SEC=86400

cd "$(dirname "$0")/.."

wait_for_ckpt() {
  local alpha="$1"
  local ckpt_dir="./experiment/fedavg_cifar10_noiid_alpha${alpha}/model"
  local waited=0
  while ! ls "${ckpt_dir}"/model_m*_latest.pt >/dev/null 2>&1; do
    if (( waited >= MAX_WAIT_SEC )); then
      echo "Timeout waiting for ${ckpt_dir}"
      return 1
    fi
    echo "[wait] ${ckpt_dir} not ready (${waited}s elapsed)..."
    sleep "${POLL_SEC}"
    waited=$((waited + POLL_SEC))
  done
  echo "[ready] ${ckpt_dir}"
  return 0
}

for alpha in "${ALPHAS[@]}"; do
  wait_for_ckpt "${alpha}" || exit 1
done

echo "All Non-IID checkpoints ready. Starting unlearn sweep..."
bash run_ablation_noiid.sh unlearn "${GPU_ID}"
