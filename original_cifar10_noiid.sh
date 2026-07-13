#!/bin/bash
# FedAvg FL pre-training on CIFAR-10 with Dirichlet Non-IID partition.
#
# Usage:
#   bash original_cifar10_noiid.sh           # default alpha=0.3 (baseline)
#   bash original_cifar10_noiid.sh 0.5       # alpha=0.5
#   bash original_cifar10_noiid.sh 0.7 0     # alpha=0.7, GPU 0

DIRICHLET_ALPHA=${1:-0.3}
GPU_ID=${2:-1}

cd "$(dirname "$0")"
source scripts/ablation_config.sh
ablation_activate_env

mkdir -p logs
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
EXP_NAME="fedavg_cifar10_noiid_alpha${DIRICHLET_ALPHA}"
PARTITION_PATH="./data/partition_results/${EXP_NAME}_partition.pkl"
LOG_FILE="logs/${EXP_NAME}_${TIMESTAMP}.log"

echo "=========================================="
echo "FedAvg on CIFAR-10 (Non-IID Dirichlet)"
echo "  Dirichlet alpha : ${DIRICHLET_ALPHA}"
echo "  Experiment name : ${EXP_NAME}"
echo "  Log file        : ${LOG_FILE}"
echo "  Partition       : ${PARTITION_PATH}"
echo "  GPU             : ${GPU_ID}"
echo "=========================================="

CUDA_VISIBLE_DEVICES=${GPU_ID} nohup python main_FL.py \
  --n_agents 10 \
  --dir_data ./data \
  --classic fedavg \
  --data_train cifar10 \
  --data_test cifar10 \
  --n_joined 5 \
  --model_type snn \
  --lambdaR 0.1 \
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
  --dir_save ./experiment \
  --save "${EXP_NAME}" \
  --save_partition "${PARTITION_PATH}" \
  > "${LOG_FILE}" 2>&1 &

JOB_PID=$!
echo "Background job started."
echo "  PID : ${JOB_PID}"
echo "  Log : ${LOG_FILE}"
echo "监控进度: tail -f ${LOG_FILE}"
echo "终止任务: kill ${JOB_PID}"
