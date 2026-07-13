#!/bin/bash
# Re-run MIA/ReA for completed single-class ablation jobs (forget_class bugfix).
#
# Usage:
#   bash run_rerun_mia_ablation.sh              # rerun now (skip jobs with good MIA)
#   bash run_rerun_mia_ablation.sh --wait       # wait for IID queue, then rerun
#   bash run_rerun_mia_ablation.sh --job A1     # single job
#   bash run_rerun_mia_ablation.sh --dry-run
#
# Monitor:
#   tail -f logs/queue/mia_rerun/*.log

set -euo pipefail

cd "$(dirname "$0")"
source scripts/ablation_config.sh
ablation_activate_env

GPU_ID=0
WAIT=0
DRY_RUN=0
FORCE=0
JOBS=()
WANDB_PROJECT="${WANDB_PROJECT:-SFedHIFI-Ablation-MIA}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU_ID="$2"; shift 2 ;;
    --wait) WAIT=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --force) FORCE=1; shift ;;
    --job) JOBS+=("$2"); shift 2 ;;
    --project) WANDB_PROJECT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

mkdir -p logs/queue/mia_rerun results

ARGS=(--gpu-id "${GPU_ID}" --wandb-project "${WANDB_PROJECT}")
[[ "${WAIT}" -eq 1 ]] && ARGS+=(--wait)
[[ "${DRY_RUN}" -eq 1 ]] && ARGS+=(--dry-run)
[[ "${FORCE}" -eq 1 ]] && ARGS+=(--force)
for job in "${JOBS[@]}"; do
  ARGS+=(--job "${job}")
done

echo "=============================================="
echo " MIA/ReA Rerun (post ablation queue)"
echo "  GPU         : ${GPU_ID}"
echo "  W&B project : ${WANDB_PROJECT}"
echo "  Wait queue  : ${WAIT}"
echo "=============================================="

python scripts/rerun_mia_queue.py "${ARGS[@]}"

echo "Updating CSV/plots ..."
python scripts/collect_ablation_results.py --logs logs --output results/ablation_all.csv
python scripts/plot_ablation.py --csv results/ablation_all.csv --out figs/ablation

echo "Done. Logs: logs/queue/mia_rerun/"
