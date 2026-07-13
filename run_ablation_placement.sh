#!/bin/bash
# Batch sweep: adapter placement ablation on CIFAR-10 (IID).
#
# Usage:
#   bash run_ablation_placement.sh        # GPU 1
#   bash run_ablation_placement.sh 0      # GPU 0

GPU_ID=${1:-1}

FORGET_CLASSES=6
UNLEARN_ROUNDS=10
UNLEARN_LR=0.0001
UNLEARN_EPOCHS=1
DELETE_PROTOCOL=single
UNLEARN_ALPHA=0.05
ETA=0.99
REA_EPOCHS=20

PLACEMENTS=(filterbank_core shallow_fb deep_fb)

cd "$(dirname "$0")"

echo "=== Adapter placement ablation sweep ==="
for placement in "${PLACEMENTS[@]}"; do
  echo ">>> adapter_placement=${placement}"
  bash cifa10_ablation.sh \
    "${FORGET_CLASSES}" "${UNLEARN_ROUNDS}" "${UNLEARN_LR}" \
    "${UNLEARN_EPOCHS}" "${placement}" "${DELETE_PROTOCOL}" \
    "${GPU_ID}" "${UNLEARN_ALPHA}" "${ETA}" "${REA_EPOCHS}"
  sleep 2
done

echo "Jobs submitted. Collect:"
echo "  python scripts/collect_ablation_results.py --logs logs --output results/ablation_placement.csv"
