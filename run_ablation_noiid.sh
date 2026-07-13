#!/bin/bash
# Batch Non-IID ablation: sweep Dirichlet alpha in {0.3, 0.5, 0.7} (baseline paper).
#
# Step 1 (if checkpoints missing): train FL for each alpha
# Step 2: run single-class unlearning with fixed hyperparams
#
# Usage:
#   bash run_ablation_noiid.sh train          # FL only
#   bash run_ablation_noiid.sh unlearn        # unlearn only (needs ckpts)
#   bash run_ablation_noiid.sh all 0          # train + unlearn, GPU 0

MODE=${1:-unlearn}
GPU_ID=${2:-1}

ALPHAS=(0.3 0.5 0.7)
FORGET_CLASSES=6
UNLEARN_ROUNDS=10
UNLEARN_LR=0.0001
UNLEARN_EPOCHS=1
ADAPTER_PLACEMENT=filterbank_core
DELETE_PROTOCOL=single
UNLEARN_ALPHA=0.05
ETA=0.99
REA_EPOCHS=20

cd "$(dirname "$0")"

if [[ "${MODE}" == "train" || "${MODE}" == "all" ]]; then
  echo "=== Non-IID FL training sweep ==="
  for alpha in "${ALPHAS[@]}"; do
    echo ">>> Training FL checkpoint: Dirichlet alpha=${alpha}"
    bash original_cifar10_noiid.sh "${alpha}" "${GPU_ID}"
    sleep 2
  done
  echo "FL training jobs submitted. Wait for completion before unlearn."
fi

if [[ "${MODE}" == "unlearn" || "${MODE}" == "all" ]]; then
  echo "=== Non-IID unlearning sweep ==="
  for alpha in "${ALPHAS[@]}"; do
    echo ">>> Unlearning: Dirichlet alpha=${alpha}"
    bash cifa10_ablation_noiid.sh \
      "${FORGET_CLASSES}" "${UNLEARN_ROUNDS}" "${UNLEARN_LR}" \
      "${UNLEARN_EPOCHS}" "${ADAPTER_PLACEMENT}" "${DELETE_PROTOCOL}" \
      "${GPU_ID}" "${UNLEARN_ALPHA}" "${ETA}" "${alpha}" "${REA_EPOCHS}"
    sleep 2
  done
  echo "Unlearning jobs submitted."
fi

echo "Done. Collect results with:"
echo "  python scripts/collect_ablation_results.py --logs logs --output results/ablation_noiid.csv"
