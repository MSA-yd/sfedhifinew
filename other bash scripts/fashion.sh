FORGET_CLASSES=${1:-6}
ADAPTER_PLACEMENT=${2:-filterbank_core}
DELETE_PROTOCOL=${3:-single}
echo "=========================================="
echo "MIA Evaluation — SFedHIFI-SNN Unlearning"
echo "  FL checkpoint : experiment/test (original)"
echo "  forget_class  : 6"
echo "  n_shadow     : 3  (shadow models)"
echo "  n_epochs_attack: 30 (attack model training)"
echo "=========================================="

cd "$(dirname "$0")"

TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
LOG_FILE="logs/run_unlearning_MIA_${TIMESTAMP}.log"

nohup env CUDA_VISIBLE_DEVICES=1 RUN_MIA=1 python main_unlearning_measure.py \
    --dir_data ./data \
    --data_train fashionmnist \
    --data_test fashionmnist \
    --n_agents 10 \
    --n_joined 5 \
    --model_type snn \
    --sn_type lif \
    --tucker \
    --split iid \
    --T 10 \
    --local_epochs 2 \
    --batch_size 32 \
    --epochs 500 \
    --decay step-250-375 \
    --lr 0.1 \
    --fraction_list 0.25,0.5,0.75,1 \
    --template ResNet18 \
    --model spiking_cnn_flanc \
    --basis_fraction 0.125 \
    --n_basis 0.25 \
    --dir_save ./experiment \
    --save test \
    --ckpt_dir ./experiment/test \
    --resume latest \
    --unlearn \
    --forget_classes "${FORGET_CLASSES}" \
    --delete_protocol "${DELETE_PROTOCOL}" \
    --adapter_placement "${ADAPTER_PLACEMENT}" \
    --n_shadow 3 \
    --n_epochs_attack 30 \
    --unlearn_rounds 1 \
    --unlearn_epochs 10 \
    --unlearn_lr 0.01 \
    --unlearn_wd 1e-4 \
    --topk_layer 4 \
    --eta 0.99 \
    --unlearn_inference_mode unlearned \
  > "${LOG_FILE}" 2>&1 &

echo "Started. PID=$!"
echo "Log: ${LOG_FILE}"
echo "Results: ./experiment/test_unlearned/MIA_results/"