#!/bin/bash
# Shared ablation configuration for CIFAR-10 / CIFAR-100 / Fashion-MNIST.
#
# Usage (from repo root):
#   source scripts/ablation_config.sh
#   ablation_set_dataset cifar10
#   echo "${ABLATION_CKPT_DIR}"

ablation_set_dataset() {
  local ds="${1:-cifar10}"
  ABLATION_DATASET="${ds}"

  case "${ds}" in
    cifar10)
      ABLATION_MAIN="main_unlearning_measure_cifar10.py"
      ABLATION_DATA_TRAIN="cifar10"
      ABLATION_DATA_TEST="cifar10"
      ABLATION_MODEL="spiking_resnet_flanc"
      ABLATION_TEMPLATE="ResNet18"
      ABLATION_EPOCHS=500
      ABLATION_DECAY="step-250-375"
      ABLATION_LR=0.1
      ABLATION_CKPT_DIR="./experiment/fedavg_cifar10_iid"
      ABLATION_SAVE_DIR="./experiment_unlearn_cifar10_iid"
      ABLATION_LOG_PREFIX="cifar10"
      ABLATION_RESULT_TXT="unlearning_comm_comp_cifar10.txt"
      ABLATION_DEFAULT_FORGET="6"
      ;;
    cifar100)
      ABLATION_MAIN="main_unlearning_measure_cifar100.py"
      ABLATION_DATA_TRAIN="cifar100"
      ABLATION_DATA_TEST="cifar100"
      ABLATION_MODEL="spiking_resnet_flanc"
      ABLATION_TEMPLATE="ResNet18"
      ABLATION_EPOCHS=800
      ABLATION_DECAY="step-300-575"
      ABLATION_LR=0.1
      ABLATION_CKPT_DIR="./experiment/fedavg_cifar100_iid"
      ABLATION_SAVE_DIR="./experiment_unlearn_cifar100_iid"
      ABLATION_LOG_PREFIX="cifar100"
      ABLATION_RESULT_TXT="unlearning_comm_comp_cifar100.txt"
      ABLATION_DEFAULT_FORGET="6"
      ;;
    fashion|fashionmnist)
      ABLATION_DATASET="fashion"
      ABLATION_MAIN="main_unlearning_measure.py"
      ABLATION_DATA_TRAIN="fashionmnist"
      ABLATION_DATA_TEST="fashionmnist"
      ABLATION_MODEL="spiking_cnn_flanc"
      ABLATION_TEMPLATE="ResNet18"
      ABLATION_EPOCHS=500
      ABLATION_DECAY="step-250-375"
      ABLATION_LR=0.01
      ABLATION_CKPT_DIR="./experiment/test"
      ABLATION_SAVE_DIR="./experiment_unlearn_fashion_iid"
      ABLATION_LOG_PREFIX="fashion"
      ABLATION_RESULT_TXT="unlearning_comm_comp.txt"
      ABLATION_DEFAULT_FORGET="6"
      ;;
    *)
      echo "ERROR: unknown dataset '${ds}'. Use cifar10, cifar100, or fashion." >&2
      return 1
      ;;
  esac

  ABLATION_SPLIT="${ABLATION_SPLIT:-iid}"
  ABLATION_DIRICHLET_ALPHA="${ABLATION_DIRICHLET_ALPHA:-}"
}

ablation_activate_env() {
  for candidate in \
    "${HOME}/miniconda3/etc/profile.d/conda.sh" \
    "${HOME}/anaconda3/etc/profile.d/conda.sh"; do
    if [[ -f "${candidate}" ]]; then
      # shellcheck disable=SC1090
      source "${candidate}"
      conda activate sfedhifi 2>/dev/null || true
      return 0
    fi
  done
  echo "WARNING: conda.sh not found; using current shell python." >&2
}

ablation_common_python_args() {
  cat <<EOF
--dir_data ./data
--data_train ${ABLATION_DATA_TRAIN}
--data_test ${ABLATION_DATA_TEST}
--n_agents 10
--n_joined 5
--model_type snn
--sn_type lif
--split ${ABLATION_SPLIT}
--T 10
--local_epochs 2
--batch_size 32
--epochs ${ABLATION_EPOCHS}
--decay ${ABLATION_DECAY}
--lr ${ABLATION_LR}
--fraction_list 0.25,0.5,0.75,1
--template ${ABLATION_TEMPLATE}
--model ${ABLATION_MODEL}
--basis_fraction 0.125
--n_basis 0.25
EOF
}
