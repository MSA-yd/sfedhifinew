#!/bin/bash
# Unified ablation sweep for cifar10 / cifar100 / fashion.
#
# Usage:
#   bash run_ablation_sweep.sh cifar10 alpha [GPU_ID]
#   bash run_ablation_sweep.sh cifar100 eta 0
#   bash run_ablation_sweep.sh fashion placement 1
#
# Sweeps: alpha | eta | placement | protocols

DATASET=${1:-cifar10}
SWEEP=${2:-alpha}
GPU_ID=${3:-1}

FORGET_CLASSES=6
UNLEARN_ROUNDS=10
UNLEARN_LR=0.0001
UNLEARN_EPOCHS=1
DELETE_PROTOCOL=single
UNLEARN_ALPHA=0.05
ETA=0.99
REA_EPOCHS=20
ADAPTER_PLACEMENT=filterbank_core

cd "$(dirname "$0")"

case "${DATASET}" in
  cifar10)  RUNNER="cifa10_ablation.sh" ;;
  cifar100) RUNNER="cifar100_ablation.sh"; UNLEARN_LR=0.0001 ;;
  fashion)  RUNNER="fashion_ablation.sh"; UNLEARN_LR=0.01 ;;
  *)
    echo "Unknown dataset: ${DATASET}. Use cifar10, cifar100, or fashion."
    exit 1
    ;;
esac

run_one() {
  bash "${RUNNER}" \
    "${FORGET_CLASSES}" "${UNLEARN_ROUNDS}" "${UNLEARN_LR}" \
    "${UNLEARN_EPOCHS}" "${ADAPTER_PLACEMENT}" "${DELETE_PROTOCOL}" \
    "${GPU_ID}" "${UNLEARN_ALPHA}" "${ETA}" "${REA_EPOCHS}"
  sleep 2
}

echo "=== ${DATASET} / ${SWEEP} ablation sweep ==="

case "${SWEEP}" in
  alpha)
    for UNLEARN_ALPHA in 0.01 0.05 0.1 0.5; do
      echo ">>> unlearn_alpha=${UNLEARN_ALPHA}"
      run_one
    done
    ;;
  eta)
    for ETA in 0.90 0.95 0.99 0.995; do
      echo ">>> eta=${ETA}"
      run_one
    done
    ;;
  placement)
    for ADAPTER_PLACEMENT in filterbank_core shallow_fb deep_fb; do
      echo ">>> adapter_placement=${ADAPTER_PLACEMENT}"
      run_one
    done
    ;;
  protocols)
    DELETE_PROTOCOL=multi_union
    FORGET_CLASSES="6,8"
    echo ">>> forget=${FORGET_CLASSES} protocol=multi_union"
    run_one
    FORGET_CLASSES="6,8,9"
    echo ">>> forget=${FORGET_CLASSES} protocol=multi_union"
    run_one
    FORGET_CLASSES="6,8"
    DELETE_PROTOCOL=patch_composition
    echo ">>> forget=${FORGET_CLASSES} protocol=patch_composition"
    run_one
    FORGET_CLASSES="6,8,9"
    echo ">>> forget=${FORGET_CLASSES} protocol=patch_composition"
    run_one
    FORGET_CLASSES="6,8"
    DELETE_PROTOCOL=sequential_training
    echo ">>> forget=${FORGET_CLASSES} protocol=sequential_training"
    run_one
    FORGET_CLASSES="6,8,9"
    echo ">>> forget=${FORGET_CLASSES} protocol=sequential_training"
    run_one
    ;;
  *)
    echo "Unknown sweep: ${SWEEP}. Use alpha, eta, placement, or protocols."
    exit 1
    ;;
esac

echo "Jobs submitted. Collect:"
echo "  python scripts/collect_ablation_results.py --logs logs --output results/ablation_${DATASET}_${SWEEP}.csv"
