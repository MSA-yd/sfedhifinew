FORGET_CLASS=${1:-6}
UNLEARN_ROUNDS=${2:-5}
UNLEARN_LR=${3:-0.0001}
UNLEARN_EPOCHS=${4:-5}

ORIG_CKPT_DIR="./experiment/fedavg_cifar100_iid"
UNLEARN_SAVE_DIR="./experiment_unlearn_cifar100_iid"
RETRAIN_CKPT_DIR="./experiment_retrain/fedavg_cifar100_retrain"
DATA_DIR="./data"

mkdir -p logs
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
LOG_FILE="logs/unlearning_measure_cifar100_${TIMESTAMP}.log"

echo "============================================"
echo "SFedHIFI 类遗忘测量 — CIFAR-100 (Full Pipeline)"
echo "  Forget class  : ${FORGET_CLASS}"
echo "  Unlearn rounds: ${UNLEARN_ROUNDS}"
echo "  Unlearn LR   : ${UNLEARN_LR}"
echo "  Unlearn epochs: ${UNLEARN_EPOCHS}"
echo "  Unlearn alpha : 0.05"
echo "  FL checkpoint : ${ORIG_CKPT_DIR}"
echo "  Retrain ckpt  : ${RETRAIN_CKPT_DIR}"
echo "  Save dir     : ${UNLEARN_SAVE_DIR}"
echo "  Log file     : ${LOG_FILE}"
echo "============================================"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate sfedhifi

cd "$(dirname "$0")"

nohup env CUDA_VISIBLE_DEVICES=0 python -u main_unlearning_measure_cifar100.py \
    --dir_data "${DATA_DIR}" \
    --data_train cifar100 \
    --data_test cifar100 \
    --n_agents 10 \
    --n_joined 5 \
    --model_type snn \
    --sn_type lif \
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
    --save "${UNLEARN_SAVE_DIR}" \
    --resume latest \
    --ckpt_dir "${ORIG_CKPT_DIR}" \
    --unlearn \
    --forget_class "${FORGET_CLASS}" \
    --unlearn_lr "${UNLEARN_LR}" \
    --unlearn_wd 1e-4 \
    --unlearn_epochs "${UNLEARN_EPOCHS}" \
    --unlearn_rounds "${UNLEARN_ROUNDS}" \
    --unlearn_alpha 0.5 \
    --topk_layer 4 \
    --eta 0.96 \
    --retain_ratio 0.8 \
    --eval_mia \
    --n_shadow 3 \
    --n_epochs_attack 30 \
    --mia_client_id 0 \
    > "${LOG_FILE}" 2>&1 &

JOB_PID=$!
echo "Background job started."
echo "  PID  : ${JOB_PID}"
echo "  Log  : ${LOG_FILE}"
echo ""
echo "监控进度: tail -f ${LOG_FILE}"
echo "终止任务: kill ${JOB_PID}"