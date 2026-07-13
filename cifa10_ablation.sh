#!/bin/bash
#跑之前看一下消融readme.md这个文件，里面有注明变量的含义有哪些
#改参数直接改脚本参数即可，如果比如如果单独遗忘的是第6类就改成{1:-6},然后DELETE_PROTOCOL改成DELETE_PROTOCOL=${6:-single}
FORGET_CLASSES=${1:-6}
UNLEARN_ROUNDS=${2:-10}
UNLEARN_LR=${3:-0.0001}
UNLEARN_EPOCHS=${4:-1}
ADAPTER_PLACEMENT=${5:-filterbank_core}
DELETE_PROTOCOL=${6:-single}
GPU_ID=${7:-1}
UNLEARN_ALPHA=${8:-0.05}
ETA=${9:-0.99}
REA_EPOCHS=${10:-20}

ORIG_CKPT_DIR="./experiment/fedavg_cifar10_iid"
UNLEARN_SAVE_DIR="./experiment_unlearn_cifar10_iid"
DATA_DIR="./data"

mkdir -p logs
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
LOG_FILE="logs/cifar10_${DELETE_PROTOCOL}_${ADAPTER_PLACEMENT}_${FORGET_CLASSES//,/}_${TIMESTAMP}.log"

echo "============================================"
echo "SFedHIFI CIFAR-10 Unlearning Ablation"
echo "  Forget classes : ${FORGET_CLASSES}"
echo "  Delete protocol: ${DELETE_PROTOCOL}"
echo "  Adapter place  : ${ADAPTER_PLACEMENT}"
echo "  Unlearn rounds : ${UNLEARN_ROUNDS}"
echo "  Unlearn LR     : ${UNLEARN_LR}"
echo "  Unlearn epochs : ${UNLEARN_EPOCHS}"
echo "  Unlearn alpha  : ${UNLEARN_ALPHA}"
echo "  Saliency eta   : ${ETA}"
echo "  ReA epochs     : ${REA_EPOCHS}"
echo "  FL checkpoint  : ${ORIG_CKPT_DIR}"
echo "  Save dir       : ${UNLEARN_SAVE_DIR}"
echo "  GPU            : ${GPU_ID}"
echo "  Log file       : ${LOG_FILE}"
echo "============================================"

cd "$(dirname "$0")"
source scripts/ablation_config.sh
ablation_activate_env

WANDB_ARGS=""
if [[ "${USE_WANDB:-0}" == "1" ]]; then
  WANDB_ARGS="--use_wandb --wandb_project ${WANDB_PROJECT:-SFedHIFI-Ablation} --wandb_mode ${WANDB_MODE:-online}"
  if [[ -n "${WANDB_RUN_NAME:-}" ]]; then
    WANDB_ARGS="${WANDB_ARGS} --wandb_run_name ${WANDB_RUN_NAME}"
  fi
  if [[ -n "${WANDB_ENTITY:-}" ]]; then
    WANDB_ARGS="${WANDB_ARGS} --wandb_entity ${WANDB_ENTITY}"
  fi
fi

PYTHON_CMD=(
  env CUDA_VISIBLE_DEVICES=${GPU_ID} python -u main_unlearning_measure_cifar10.py
  --dir_data "${DATA_DIR}"
  --data_train cifar10
  --data_test cifar10
  --n_agents 10
  --n_joined 5
  --model_type snn
  --sn_type lif
  --split iid
  --T 10
  --local_epochs 2
  --batch_size 32
  --epochs 500
  --decay step-250-375
  --lr 0.1
  --fraction_list 0.25,0.5,0.75,1
  --template ResNet18
  --model spiking_resnet_flanc
  --basis_fraction 0.125
  --n_basis 0.25
  --save "${UNLEARN_SAVE_DIR}"
  --resume latest
  --ckpt_dir "${ORIG_CKPT_DIR}"
  --unlearn
  --eval_mia
  --save_patch "${UNLEARN_SAVE_DIR}/patches/cifar10_${DELETE_PROTOCOL}_${ADAPTER_PLACEMENT}_${FORGET_CLASSES//,/}_r${UNLEARN_ROUNDS}_a${UNLEARN_ALPHA}_eta${ETA}.pt"
  --forget_classes "${FORGET_CLASSES}"
  --delete_protocol "${DELETE_PROTOCOL}"
  --unlearn_lr "${UNLEARN_LR}"
  --unlearn_wd 1e-4
  --unlearn_epochs "${UNLEARN_EPOCHS}"
  --unlearn_rounds "${UNLEARN_ROUNDS}"
  --unlearn_alpha "${UNLEARN_ALPHA}"
  --topk_layer 4
  --eta "${ETA}"
  --adapter_placement "${ADAPTER_PLACEMENT}"
  --retain_ratio 0.8
  --rea_epochs "${REA_EPOCHS}"
)

if [[ -n "${WANDB_ARGS}" ]]; then
  # shellcheck disable=SC2206
  WANDB_ARR=(${WANDB_ARGS})
  PYTHON_CMD+=("${WANDB_ARR[@]}")
fi

if [[ "${BLOCKING:-0}" == "1" ]]; then
  "${PYTHON_CMD[@]}" 2>&1 | tee "${LOG_FILE}"
  exit "${PIPESTATUS[0]}"
fi

nohup "${PYTHON_CMD[@]}" > "${LOG_FILE}" 2>&1 &

JOB_PID=$!
echo "Background job started."
echo "  PID : ${JOB_PID}"
echo "  Log : ${LOG_FILE}"
echo "监控进度: tail -f ${LOG_FILE}"
echo "终止任务: kill ${JOB_PID}"