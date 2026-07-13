#!/bin/bash
# Batch sweep: saliency ratio eta ablation on CIFAR-10 (IID).
#
# Usage:
#   bash run_ablation_eta.sh
#   bash run_ablation_eta.sh 0

GPU_ID=${1:-1}

FORGET_CLASSES=6
UNLEARN_ROUNDS=10
UNLEARN_LR=0.0001
UNLEARN_EPOCHS=1
ADAPTER_PLACEMENT=filterbank_core
DELETE_PROTOCOL=single
UNLEARN_ALPHA=0.05
REA_EPOCHS=20

ETAS=(0.90 0.95 0.99 0.995)

cd "$(dirname "$0")"

echo "=== Saliency eta ablation sweep ==="
for eta in "${ETAS[@]}"; do
  echo ">>> eta=${eta}"
  bash cifa10_ablation.sh \
    "${FORGET_CLASSES}" "${UNLEARN_ROUNDS}" "${UNLEARN_LR}" \
    "${UNLEARN_EPOCHS}" "${ADAPTER_PLACEMENT}" "${DELETE_PROTOCOL}" \
    "${GPU_ID}" "${UNLEARN_ALPHA}" "${eta}" "${REA_EPOCHS}"
  sleep 2
done

echo "Jobs submitted. Collect:"
echo "  python scripts/collect_ablation_results.py --logs logs --output results/ablation_eta.csv"
