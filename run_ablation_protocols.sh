#!/bin/bash
# Batch sweep: multi-class deletion & sequential deletion protocols.
#
# Covers:
#   - multi_union vs patch_composition (2-class and 3-class)
#   - sequential_training vs patch_composition (2-class and 3-class)
#
# Usage:
#   bash run_ablation_protocols.sh
#   bash run_ablation_protocols.sh 0

GPU_ID=${1:-1}

UNLEARN_ROUNDS=10
UNLEARN_LR=0.0001
UNLEARN_EPOCHS=1
ADAPTER_PLACEMENT=filterbank_core
UNLEARN_ALPHA=0.05
ETA=0.99
REA_EPOCHS=20

cd "$(dirname "$0")"

run_case() {
  local forget="$1"
  local protocol="$2"
  echo ">>> forget=${forget} protocol=${protocol}"
  bash cifa10_ablation.sh \
    "${forget}" "${UNLEARN_ROUNDS}" "${UNLEARN_LR}" \
    "${UNLEARN_EPOCHS}" "${ADAPTER_PLACEMENT}" "${protocol}" \
    "${GPU_ID}" "${UNLEARN_ALPHA}" "${ETA}" "${REA_EPOCHS}"
  sleep 2
}

echo "=== Multi-class simultaneous deletion ==="
run_case "6,8" multi_union
run_case "6,8,9" multi_union
run_case "6,8" patch_composition
run_case "6,8,9" patch_composition

echo "=== Sequential deletion requests ==="
run_case "6,8" sequential_training
run_case "6,8,9" sequential_training

echo "Jobs submitted. Collect:"
echo "  python scripts/collect_ablation_results.py --logs logs --output results/ablation_protocols.csv"
