cifa10:
EXP_NAME="fedavg_cifar10_iid"
PARTITION_PATH="./data/partition_results/${EXP_NAME}_partition.pkl"

echo "=========================================="
echo "FedAvg on CIFAR-10 (IID)"
echo "  Log file: ${LOG_FILE}"
echo "  Partition will be saved to:"
echo "  ${PARTITION_PATH}"
echo "=========================================="

CUDA_VISIBLE_DEVICES=1 nohup python main_FL.py \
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
  --dir_save ./experiment \
  --save ${EXP_NAME} \
  --save_partition ${PARTITION_PATH} > ${LOG_FILE} 2>&1 &

echo "Background job started, PID: $!"
echo "Log: ${LOG_FILE}"
--------------------------------------------------------------------------------------------
cifa100
#!/bin/bash

# FedAvg Baseline on CIFAR-100 (IID)
# Uses --classic fedavg (no Tucker decomposition)

source ~/miniconda3/etc/profile.d/conda.sh
conda activate sfedhifi

# Generate timestamped log path
LOG_DIR="./logs"
mkdir -p ${LOG_DIR}
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/fedavg_cifar100_${TIMESTAMP}.log"

EXP_NAME="fedavg_cifar100_iid"
PARTITION_PATH="./data/partition_results/${EXP_NAME}_partition.pkl"

echo "=========================================="
echo "FedAvg on CIFAR-100 (IID)"
echo "  Log file: ${LOG_FILE}"
echo "  Partition will be saved to:"
echo "  ${PARTITION_PATH}"
echo "=========================================="

CUDA_VISIBLE_DEVICES=0 nohup python main_FL.py \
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
  --dir_save ./experiment \
  --save ${EXP_NAME} \
  --save_partition ${PARTITION_PATH} > ${LOG_FILE} 2>&1 &

echo "Background job started, PID: $!"
echo "Log: ${LOG_FILE}"
----------------------------------------------------------------------------
fashionmnist

# FedAvg Baseline on Fashion-MNIST

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sfedhifi

# Save paths
EXP_NAME="fedavg_fashion_mnist_iid"
PARTITION_PATH="./data/partition_results/${EXP_NAME}_partition.pkl"

echo "=========================================="
echo "FedAvg Fashion-MNIST Training"
echo "=========================================="
echo "Partition will be saved to:"
echo "  ${PARTITION_PATH}"
echo "=========================================="

CUDA_VISIBLE_DEVICES=0 python main_FL.py \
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
  --save_partition ${PARTITION_PATH}
