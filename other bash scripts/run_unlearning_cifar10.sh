#!/bin/bash

# CIFAR-10 unlearning measurement
# Usage:
#   bash run_unlearning_measure_cifar10_full.sh
#   bash run_unlearning_measure_cifar10_full.sh 6,8 1 0.0001 1 filterbank_core multi_union
#   bash run_unlearning_measure_cifar10_full.sh 6,8 1 0.0001 1 filterbank_core sequential_training
#   bash run_unlearning_measure_cifar10_full.sh 6,8 1 0.0001 1 filterbank_core patch_composition
#   bash run_unlearning_measure_cifar10_full.sh 6,8 1 0.0001 1 filterbank_core both

FORGET_CLASSES=${1:-6,8,9}
UNLEARN_ROUNDS=${2:-1}
UNLEARN_LR=${3:-0.0001}
UNLEARN_EPOCHS=${4:-1}
ADAPTER_PLACEMENT=${5:-filterbank_core}
DELETE_PROTOCOL=${6:-multi_union}

ORIG_CKPT_DIR="./experiment/fedavg_cifar10_iid"
UNLEARN_SAVE_DIR="./experiment_unlearn_cifar10_iid"
RETRAIN_CKPT_DIR="./experiment_retrain/fedavg_cifar10_retrain"
DATA_DIR="./data"

mkdir -p logs
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
LOG_FILE="logs/unlearning_measure_cifar10_${DELETE_PROTOCOL}_${FORGET_CLASSES//,/}_$TIMESTAMP.log"

echo "============================================"
echo "SFedHIFI 类遗忘测量 — CIFAR-10"
echo "  Forget classes : ${FORGET_CLASSES}"
echo "  Delete protocol: ${DELETE_PROTOCOL}"
echo "  Adapter place  : ${ADAPTER_PLACEMENT}"
echo "  Unlearn rounds : ${UNLEARN_ROUNDS}"
echo "  Unlearn LR     : ${UNLEARN_LR}"
echo "  Unlearn epochs : ${UNLEARN_EPOCHS}"
echo "  Unlearn alpha  : 0.05"
echo "  FL checkpoint  : ${ORIG_CKPT_DIR}"
echo "  Retrain ckpt   : ${RETRAIN_CKPT_DIR}"
echo "  Save dir       : ${UNLEARN_SAVE_DIR}"
echo "  Log file       : ${LOG_FILE}"
echo "============================================"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate sfedhifi

cd "$(dirname "$0")"

nohup env CUDA_VISIBLE_DEVICES=1 python -u main_unlearning_measure_cifar10.py \
    --dir_data "${DATA_DIR}" \
    --data_train cifar10 \
    --data_test cifar10 \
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
    --forget_classes "${FORGET_CLASSES}" \
    --delete_protocol "${DELETE_PROTOCOL}" \
    --unlearn_lr "${UNLEARN_LR}" \
    --unlearn_wd 1e-4 \
    --unlearn_epochs "${UNLEARN_EPOCHS}" \
    --unlearn_rounds "${UNLEARN_ROUNDS}" \
    --unlearn_alpha 0.05 \
    --topk_layer 4 \
    --eta 0.99 \
    --adapter_placement "${ADAPTER_PLACEMENT}" \
    --retain_ratio 0.8 \
    > "${LOG_FILE}" 2>&1 &

JOB_PID=$!
echo "Background job started."
echo "  PID  : ${JOB_PID}"
echo "  Log  : ${LOG_FILE}"
echo ""
echo "监控进度: tail -f ${LOG_FILE}"
echo "终止任务: kill ${JOB_PID}"