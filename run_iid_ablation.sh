#!/bin/bash
# Launch CIFAR-10 IID ablation on this server (2-GPU preset) with W&B + monitoring.
#
# Usage:
#   bash run_iid_ablation.sh                 # 2 GPUs, W&B online
#   bash run_iid_ablation.sh --offline         # W&B offline mode
#   bash run_iid_ablation.sh --gpu0-only 0     # only alpha+placement on GPU 0
#   bash run_iid_ablation.sh --dry-run
#
# Monitor (separate terminal):
#   python scripts/monitor_ablation.py --watch --tail
#   tail -f logs/queue/*.log

set -euo pipefail

cd "$(dirname "$0")"
source scripts/ablation_config.sh
ablation_activate_env

USE_WANDB=1
WANDB_MODE="${WANDB_MODE:-online}"
WANDB_PROJECT="${WANDB_PROJECT:-SFedHIFI-Ablation}"
DRY_RUN=0
GPU0_ONLY=0
GPU0_ID=0
GPU1_ID=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --offline) WANDB_MODE=offline; shift ;;
    --no-wandb) USE_WANDB=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --gpu0-only) GPU0_ONLY=1; shift ;;
    --gpu0) GPU0_ID="$2"; shift 2 ;;
    --gpu1) GPU1_ID="$2"; shift 2 ;;
    --project) WANDB_PROJECT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

mkdir -p logs/queue results figs/ablation

echo "=============================================="
echo " SFedHIFI IID Ablation Launcher"
echo "  W&B project : ${WANDB_PROJECT}"
echo "  W&B mode    : ${WANDB_MODE}"
echo "  GPU0        : ${GPU0_ID} (alpha + placement)"
if [[ "${GPU0_ONLY}" -eq 0 ]]; then
  echo "  GPU1        : ${GPU1_ID} (eta + protocols)"
fi
echo "=============================================="

if ! ls experiment/fedavg_cifar10_iid/model/model_m*_latest.pt >/dev/null 2>&1; then
  echo "ERROR: missing CIFAR-10 IID checkpoints."
  exit 1
fi

python - <<'PY' || pip install -q wandb
import wandb
PY

QUEUE_ARGS=(--skip-completed --wandb-project "${WANDB_PROJECT}" --wandb-mode "${WANDB_MODE}")
if [[ "${USE_WANDB}" -eq 1 ]]; then
  QUEUE_ARGS+=(--use-wandb)
else
  QUEUE_ARGS+=(--no-wandb)
fi
if [[ "${DRY_RUN}" -eq 1 ]]; then
  QUEUE_ARGS+=(--dry-run)
fi

PIDS=()

python scripts/run_ablation_queue.py --preset gpu0 --gpu-id "${GPU0_ID}" "${QUEUE_ARGS[@]}" &
PIDS+=($!)
echo "Started GPU${GPU0_ID} queue PID=$!"

if [[ "${GPU0_ONLY}" -eq 0 ]]; then
  python scripts/run_ablation_queue.py --preset gpu1 --gpu-id "${GPU1_ID}" "${QUEUE_ARGS[@]}" &
  PIDS+=($!)
  echo "Started GPU${GPU1_ID} queue PID=$!"
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  wait "${PIDS[@]}" || true
  echo "Dry-run finished."
  exit 0
fi

echo ""
echo "Monitor: python scripts/monitor_ablation.py --watch --tail"
echo "W&B:     https://wandb.ai (project=${WANDB_PROJECT})"
echo ""

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then
    FAIL=1
  fi
done

echo "Collecting results..."
python scripts/collect_ablation_results.py --logs logs --output results/ablation_all.csv
python scripts/plot_ablation.py --csv results/ablation_all.csv --out figs/ablation

if [[ "${FAIL}" -ne 0 ]]; then
  echo "Some jobs failed. Check: python scripts/monitor_ablation.py"
  exit 1
fi

echo "All IID ablation jobs completed."
echo "CSV : results/ablation_all.csv"
echo "Figs: figs/ablation/"
echo ""
echo "If MIA was run with the old forget_class bug, rerun:"
echo "  bash run_rerun_mia_ablation.sh --wait --gpu 0"
