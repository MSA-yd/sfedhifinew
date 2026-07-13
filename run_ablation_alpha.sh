#!/bin/bash
# Batch sweep: unlearn_alpha ablation on CIFAR-10 (IID).
#
# Usage:
#   bash run_ablation_alpha.sh        # GPU 1
#   bash run_ablation_alpha.sh 0      # GPU 0

GPU_ID=${1:-1}

FORGET_CLASSES=6
UNLEARN_ROUNDS=10
UNLEARN_LR=0.0001
UNLEARN_EPOCHS=1
ADAPTER_PLACEMENT=filterbank_core
DELETE_PROTOCOL=single
ETA=0.99
REA_EPOCHS=20

ALPHAS=(0.01 0.05 0.1 0.5)

cd "$(dirname "$0")"

echo "=== Unlearn alpha ablation sweep ==="
for alpha in "${ALPHAS[@]}"; do
  echo ">>> unlearn_alpha=${alpha}"
  bash cifa10_ablation.sh \
    "${FORGET_CLASSES}" "${UNLEARN_ROUNDS}" "${UNLEARN_LR}" \
    "${UNLEARN_EPOCHS}" "${ADAPTER_PLACEMENT}" "${DELETE_PROTOCOL}" \
    "${GPU_ID}" "${alpha}" "${ETA}" "${REA_EPOCHS}"
  sleep 2
done

echo "Jobs submitted. Collect:"
echo "  python scripts/collect_ablation_results.py --logs logs --output results/ablation_alpha.csv"
