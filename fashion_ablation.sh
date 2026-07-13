#!/bin/bash
# Fashion-MNIST unlearning ablation (mirrors cifa10_ablation.sh).
#
# Usage:
#   bash fashion_ablation.sh [FORGET] [ROUNDS] [LR] [EPOCHS] [PLACEMENT] [PROTOCOL] [GPU] [ALPHA] [ETA] [REA_EPOCHS]

FORGET_CLASSES=${1:-6}
UNLEARN_ROUNDS=${2:-10}
UNLEARN_LR=${3:-0.01}
UNLEARN_EPOCHS=${4:-1}
ADAPTER_PLACEMENT=${5:-filterbank_core}
DELETE_PROTOCOL=${6:-single}
GPU_ID=${7:-1}
UNLEARN_ALPHA=${8:-0.05}
ETA=${9:-0.99}
REA_EPOCHS=${10:-20}

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"
source scripts/ablation_config.sh
ablation_set_dataset fashion

ORIG_CKPT_DIR="${ABLATION_CKPT_DIR}"
UNLEARN_SAVE_DIR="${ABLATION_SAVE_DIR}"
DATA_DIR="./data"

mkdir -p logs "${UNLEARN_SAVE_DIR}/patches"
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
LOG_FILE="logs/fashion_${DELETE_PROTOCOL}_${ADAPTER_PLACEMENT}_${FORGET_CLASSES//,/}_${TIMESTAMP}.log"
PATCH_FILE="${UNLEARN_SAVE_DIR}/patches/fashion_${DELETE_PROTOCOL}_${ADAPTER_PLACEMENT}_${FORGET_CLASSES//,/}_r${UNLEARN_ROUNDS}_a${UNLEARN_ALPHA}_eta${ETA}.pt"

echo "============================================"
echo "SFedHIFI Fashion-MNIST Unlearning Ablation"
echo "  Forget classes : ${FORGET_CLASSES}"
echo "  Delete protocol: ${DELETE_PROTOCOL}"
echo "  Adapter place  : ${ADAPTER_PLACEMENT}"
echo "  Unlearn rounds : ${UNLEARN_ROUNDS}"
echo "  Unlearn LR     : ${UNLEARN_LR}"
echo "  Unlearn alpha  : ${UNLEARN_ALPHA}"
echo "  Saliency eta   : ${ETA}"
echo "  ReA epochs     : ${REA_EPOCHS}"
echo "  FL checkpoint  : ${ORIG_CKPT_DIR}"
echo "  Log file       : ${LOG_FILE}"
echo "============================================"

if ! ls "${ORIG_CKPT_DIR}/model"/model_m*_latest.pt >/dev/null 2>&1; then
  echo "ERROR: checkpoint not found under ${ORIG_CKPT_DIR}/model/"
  echo "Train FL first or set ckpt to ./experiment/fedavg_fashion_mnist_iid if available."
  exit 1
fi

ablation_activate_env

nohup env CUDA_VISIBLE_DEVICES=${GPU_ID} python -u "${ABLATION_MAIN}" \
    --dir_data "${DATA_DIR}" \
    --data_train fashionmnist \
    --data_test fashionmnist \
    --n_agents 10 \
    --n_joined 5 \
    --model_type snn \
    --sn_type lif \
    --split iid \
    --T 10 \
    --local_epochs 2 \
    --batch_size 32 \
    --epochs 500 \
    --decay step-250-375 \
    --lr 0.01 \
    --fraction_list 0.25,0.5,0.75,1 \
    --template ResNet18 \
    --model spiking_cnn_flanc \
    --basis_fraction 0.125 \
    --n_basis 0.25 \
    --dir_save ./experiment \
    --save test \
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
