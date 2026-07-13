#!/bin/bash
fashionmnist:
# FedAvg Training on Dr-only data (Fashion-MNIST, excluding class 6)
# Uses pre-existing partition file: fedavg_fashion_mnist_iid_Dr_class6.pkl

source ~/miniconda3/etc/profile.d/conda.sh
conda activate sfedhifi

echo "=========================================="
echo "FedAvg on Dr-only Data (Fashion-MNIST)"
echo "  Partition: fedavg_fashion_mnist_iid_Dr_class6.pkl"
echo "  (Excludes class 6)"
echo "=========================================="

CUDA_VISIBLE_DEVICES=1 python main_FL_dr.py \
  --n_agents 10 \
  --dir_data ./data \
  --classic fedavg \
  --data_train fashionmnist \
  --data_test fashionmnist \
  --n_joined 5 \
  --model_type snn \
  --lambdaR 0.1 \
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
  --dir_save ./experiment_dr \
  --save fedavg_fashion_mnist_dr
------------------------------------------------------------------------------
cifar10
#!/bin/bash

# FedAvg Retrain on CIFAR-10 using an existing retrain partition
# Default partition file: fedavg_cifar10_iid_retrain_class6.pkl
#
# Usage:
#   bash run_fedavg_retrain_cifar10.sh
#
# Outputs:
#   - Checkpoints: ./experiment_retrain/fedavg_cifar10_retrain/model/
#   - Logs:        ./logs/fedavg_retrain_cifar10_YYYYMMDD_HHMMSS.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate sfedhifi

cd "$(dirname "$0")"

LOG_DIR="./logs"
mkdir -p "${LOG_DIR}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/fedavg_retrain_cifar10_${TIMESTAMP}.log"

EXP_NAME="fedavg_cifar10_retrain"
PARTITION_PATH="./data/partition_results/fedavg_cifar10_iid_retrain_class6.pkl"
SAVE_ROOT="./experiment_retrain"

mkdir -p "${SAVE_ROOT}"

echo "=========================================="
echo "FedAvg Retrain on CIFAR-10"
echo "  Partition : ${PARTITION_PATH}"
echo "  Save dir  : ${SAVE_ROOT}/${EXP_NAME}"
echo "  Log file  : ${LOG_FILE}"
echo "=========================================="

CUDA_VISIBLE_DEVICES=0 nohup python main_FL_retrain_cifar10.py \
  --n_agents 10 \
  --dir_data ./data \
  --classic fedavg \
  --data_train cifar10 \
  --data_test cifar10 \
  --n_joined 5 \
  --model_type snn \
  --lambdaR 0.1 \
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
  --dir_save ${SAVE_ROOT} \
  --save ${EXP_NAME} > "${LOG_FILE}" 2>&1 &

echo "Background job started, PID: $!"
echo "Log: ${LOG_FILE}"
echo "Checkpoints: ${SAVE_ROOT}/${EXP_NAME}/model/"
-----------------------------------------------------------------------
cifa100
#!/bin/bash

# FedAvg Retrain on CIFAR-100 using an existing retrain partition
# Default partition file: fedavg_cifar100_iid_retrain_class6.pkl
#
# Usage:
#   bash run_fedavg_retrain_cifar100.sh
#
# Outputs:
#   - Checkpoints: ./experiment_retrain/fedavg_cifar100_retrain/model/
#   - Logs:        ./logs/fedavg_retrain_cifar100_YYYYMMDD_HHMMSS.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate sfedhifi

cd "$(dirname "$0")"

LOG_DIR="./logs"
mkdir -p "${LOG_DIR}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/fedavg_retrain_cifar100_${TIMESTAMP}.log"

EXP_NAME="fedavg_cifar100_retrain"
PARTITION_PATH="./data/partition_results/fedavg_cifar100_iid_retrain_class6.pkl"
SAVE_ROOT="./experiment_retrain"

mkdir -p "${SAVE_ROOT}"

echo "=========================================="
echo "FedAvg Retrain on CIFAR-100"
echo "  Partition : ${PARTITION_PATH}"
echo "  Save dir  : ${SAVE_ROOT}/${EXP_NAME}"
echo "  Log file  : ${LOG_FILE}"
echo "  Epochs    : 800 (aligned with original FL training)"
echo "=========================================="

CUDA_VISIBLE_DEVICES=0 nohup python main_FL_retrain_cifar100.py \
  --n_agents 10 \
  --dir_data ./data \
  --classic fedavg \
  --data_train cifar100 \
  --data_test cifar100 \
  --n_joined 5 \
  --model_type snn \
  --split iid \
  --T 10 \
  --local_epochs 2 \
  --batch_size 32 \
  --epochs 800 \
  --decay step-300-575 \
  --lr 0.1 \
  --fraction_list 0.25,0.5,0.75,1 \
  --template ResNet18 \
  --model spiking_resnet_flanc \
  --basis_fraction 0.125 \
  --n_basis 0.25 \
  --dir_save ${SAVE_ROOT} \
  --save ${EXP_NAME} > "${LOG_FILE}" 2>&1 &

echo "Background job started, PID: $!"
echo "Log: ${LOG_FILE}"
echo "Checkpoints: ${SAVE_ROOT}/${EXP_NAME}/model/"
