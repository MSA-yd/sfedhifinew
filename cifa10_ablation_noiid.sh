#!/bin/bash
# CIFAR-10 unlearning ablation on Non-IID (Dirichlet) FL checkpoints.
#
# Prerequisite: train FL checkpoint first, e.g.:
#   bash original_cifar10_noiid.sh 0.3
#
# Usage (same 9 positional args as cifa10_ablation.sh, plus optional 10th=DIRICHLET_ALPHA):
#   bash cifa10_ablation_noiid.sh 6 10 0.0001 1 filterbank_core single 0 0.05 0.99 0.3

FORGET_CLASSES=${1:-6}
UNLEARN_ROUNDS=${2:-10}
UNLEARN_LR=${3:-0.0001}
UNLEARN_EPOCHS=${4:-1}
ADAPTER_PLACEMENT=${5:-filterbank_core}
DELETE_PROTOCOL=${6:-single}
GPU_ID=${7:-1}
UNLEARN_ALPHA=${8:-0.05}
ETA=${9:-0.99}
DIRICHLET_ALPHA=${10:-0.3}
REA_EPOCHS=${11:-20}

ORIG_CKPT_DIR="./experiment/fedavg_cifar10_noiid_alpha${DIRICHLET_ALPHA}"
UNLEARN_SAVE_DIR="./experiment_unlearn_cifar10_noiid_alpha${DIRICHLET_ALPHA}"
DATA_DIR="./data"

mkdir -p logs
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
LOG_FILE="logs/cifar10_noiid_a${DIRICHLET_ALPHA}_${DELETE_PROTOCOL}_${ADAPTER_PLACEMENT}_${FORGET_CLASSES//,/}_${TIMESTAMP}.log"
PATCH_FILE="${UNLEARN_SAVE_DIR}/patches/cifar10_noiid_a${DIRICHLET_ALPHA}_${DELETE_PROTOCOL}_${ADAPTER_PLACEMENT}_${FORGET_CLASSES//,/}_r${UNLEARN_ROUNDS}_a${UNLEARN_ALPHA}_eta${ETA}.pt"

echo "============================================"
echo "SFedHIFI CIFAR-10 Unlearning Ablation (Non-IID)"
echo "  Forget classes  : ${FORGET_CLASSES}"
echo "  Delete protocol : ${DELETE_PROTOCOL}"
echo "  Adapter place   : ${ADAPTER_PLACEMENT}"
echo "  Unlearn rounds  : ${UNLEARN_ROUNDS}"
echo "  Unlearn LR      : ${UNLEARN_LR}"
echo "  Unlearn epochs  : ${UNLEARN_EPOCHS}"
echo "  Unlearn alpha   : ${UNLEARN_ALPHA}"
echo "  Saliency eta    : ${ETA}"
echo "  Dirichlet alpha : ${DIRICHLET_ALPHA}"
echo "  ReA epochs      : ${REA_EPOCHS}"
echo "  FL checkpoint   : ${ORIG_CKPT_DIR}"
echo "  Save dir        : ${UNLEARN_SAVE_DIR}"
echo "  GPU             : ${GPU_ID}"
echo "  Log file        : ${LOG_FILE}"
echo "============================================"

if ! ls "${ORIG_CKPT_DIR}/model"/model_m*_latest.pt >/dev/null 2>&1; then
  echo "ERROR: checkpoint not found under ${ORIG_CKPT_DIR}/model/"
  echo "Run first: bash original_cifar10_noiid.sh ${DIRICHLET_ALPHA}"
  exit 1
fi

cd "$(dirname "$0")"
source scripts/ablation_config.sh
ablation_activate_env

nohup env CUDA_VISIBLE_DEVICES=${GPU_ID} python -u main_unlearning_measure_cifar10.py \
    --dir_data "${DATA_DIR}" \
    --data_train cifar10 \
    --data_test cifar10 \
    --n_agents 10 \
    --n_joined 5 \
    --model_type snn \
    --sn_type lif \
    --split noiid \
    --alpha "${DIRICHLET_ALPHA}" \
    --T 10 \
    --local_epochs 2 \
    --batch_size 32 \
    --epochs 500 \
    --decay step-250-375 \
    --lr 0.1 \
    --fraction_list 0.25,0.5,0.75,1 \
    --template ResNet18 \
    --model spiking_resnet_flanc \
    --basis_fraction 0.125 \
    --n_basis 0.25 \
    --save "${UNLEARN_SAVE_DIR}" \
    --resume latest \
    --ckpt_dir "${ORIG_CKPT_DIR}" \
    --unlearn \
    --eval_mia \
    --save_patch "${PATCH_FILE}" \
    --forget_classes "${FORGET_CLASSES}" \
    --delete_protocol "${DELETE_PROTOCOL}" \
    --unlearn_lr "${UNLEARN_LR}" \
    --unlearn_wd 1e-4 \
    --unlearn_epochs "${UNLEARN_EPOCHS}" \
    --unlearn_rounds "${UNLEARN_ROUNDS}" \
    --unlearn_alpha "${UNLEARN_ALPHA}" \
    --topk_layer 4 \
    --eta "${ETA}" \
    --adapter_placement "${ADAPTER_PLACEMENT}" \
    --retain_ratio 0.8 \
    --rea_epochs "${REA_EPOCHS}" \
    > "${LOG_FILE}" 2>&1 &

JOB_PID=$!
echo "Background job started."
echo "  PID : ${JOB_PID}"
echo "  Log : ${LOG_FILE}"
echo "监控进度: tail -f ${LOG_FILE}"
echo "终止任务: kill ${JOB_PID}"
