# SFedHIFI 遗忘消融实验交接说明

这个文件是给接手同学跑消融实验用的。目标是：不用读完整代码，只要确认权重路径，然后按 bash 参数启动实验，最后把日志里的结果填到统一 CSV 表格。

本文档以 CIFAR-10 为主。CIFAR-100 和 Fashion-MNIST 可以按同样逻辑迁移，但正式消融建议先把 CIFAR-10 跑完整。


## 0. 环境准备

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate sfedhifi
cd /home/member/ziru/SFedHIFIUL
mkdir -p logs
```

如果项目放在别的位置，把 `cd /home/member/ziru/SFedHIFIUL` 改成实际路径。


## 1. 权重路径

所有遗忘实验都从原始联邦训练权重开始加载。代码通过 `--ckpt_dir` 读取权重，不是读 retrain 权重，也不是读已经遗忘过的 patch。

一个合法的 checkpoint 目录应该包含：

```text
${CKPT_DIR}/model/model_m0_latest.pt   # 0.25 模型宽度
${CKPT_DIR}/model/model_m1_latest.pt   # 0.5 模型宽度
${CKPT_DIR}/model/model_m2_latest.pt   # 0.75 模型宽度
${CKPT_DIR}/model/model_m3_latest.pt   # 1.0 模型宽度
```

运行实验前先检查：

```bash
CKPT_DIR="./experiment/fedavg_cifar10_iid"
ls "${CKPT_DIR}/model"/model_m*_latest.pt
```

默认权重目录：

```bash
# CIFAR-10
CIFAR10_CKPT_DIR="./experiment/fedavg_cifar10_iid"

# CIFAR-100
CIFAR100_CKPT_DIR="./experiment/fedavg_cifar100_iid"

# Fashion-MNIST
FASHION_CKPT_DIR="./experiment/test"
```


## 2. 参数含义

常用参数如下：

```bash
FORGET_CLASSES="6"              # 遗忘 1 个类
FORGET_CLASSES="6,8"            # 遗忘 2 个类
FORGET_CLASSES="6,8,9"          # 遗忘 3 个类

UNLEARN_ROUNDS=10               # 正式消融固定 10 轮
UNLEARN_EPOCHS=1                # 当前 federated delete 流程里基本不生效，保留为兼容参数
UNLEARN_ALPHA=0.05              # 遗忘损失权重
ETA=0.99                        # saliency ratio

ADAPTER_PLACEMENT="filterbank_core"
ADAPTER_PLACEMENT="shallow_fb"
ADAPTER_PLACEMENT="deep_fb"

DELETE_PROTOCOL="single"
DELETE_PROTOCOL="multi_union"
DELETE_PROTOCOL="sequential_training"
DELETE_PROTOCOL="patch_composition"
```

注意：当前代码里真正控制训练轮数的是 `UNLEARN_ROUNDS`。`UNLEARN_EPOCHS` 在 federated delete 主流程里不控制循环次数，正式实验统一传 1 即可。

`DELETE_PROTOCOL` 的含义：

```text
single
  单类遗忘。适合跑 MIA / ReA。

multi_union
  多类同时删除。把多个 forget class 合成一个 D_f，一次训练一个联合 patch。

sequential_training
  顺序删除请求。比如先忘 6，再忘 8，再忘 9，adapter 连续训练。

patch_composition
  单独 patch 组合。每个类从同一个原始模型单独训练 patch，然后把 patch 组合起来。
```

`ADAPTER_PLACEMENT` 的含义：

```text
shallow_fb
  只在 filter_bank_1 挂 adapter。

deep_fb
  只在 filter_bank_2 挂 adapter。

filterbank_core
  filter_bank_1 + filter_bank_2 都挂 adapter。
```

注意：这里的 `filterbank_core` 是全部 filter-bank 核心层，不是网络所有普通卷积层/全连接层。当前不做 `all_fb`，也不做全层 adapter。

`cifa10_ablation.sh` 位置参数（共 10 个）：

```text
$1  FORGET_CLASSES
$2  UNLEARN_ROUNDS
$3  UNLEARN_LR
$4  UNLEARN_EPOCHS
$5  ADAPTER_PLACEMENT
$6  DELETE_PROTOCOL
$7  GPU_ID
$8  UNLEARN_ALPHA
$9  ETA
$10 REA_EPOCHS（默认 20，用于 ReA 曲线而非单点）
```


## 2.1 批量脚本与结果汇总

除单条 `cifa10_ablation.sh` 外，仓库还提供以下批量脚本：

```bash
# alpha 消融：0.01 / 0.05 / 0.1 / 0.5
bash run_ablation_alpha.sh [GPU_ID]

# eta 消融：0.90 / 0.95 / 0.99 / 0.995
bash run_ablation_eta.sh [GPU_ID]

# adapter placement 消融：filterbank_core / shallow_fb / deep_fb
bash run_ablation_placement.sh [GPU_ID]

# 多类删除 + 顺序删除协议对比
bash run_ablation_protocols.sh [GPU_ID]

# Non-IID：先训 FL 再跑遗忘（Dirichlet α ∈ {0.3, 0.5, 0.7}，与 baseline 一致）
bash run_ablation_noiid.sh train [GPU_ID]     # 仅 FL 训练
bash run_ablation_noiid.sh unlearn [GPU_ID]   # 仅遗忘（需已有 ckpt）
bash run_ablation_noiid.sh all [GPU_ID]       # 训练 + 遗忘

# 日志 → CSV → 图
bash run_ablation_collect.sh
# 或分步：
python scripts/collect_ablation_results.py --logs logs --output results/ablation_all.csv
python scripts/plot_ablation.py --csv results/ablation_all.csv --out figs/ablation
```

生成的图包括：alpha 曲线、eta Pareto、协议对比柱状图、ReA 曲线、资源 footprint、Non-IID 鲁棒性曲线。


## 2.2 Non-IID 实验

代码层：`--split noiid --alpha <DIRICHLET_ALPHA>` 使用 Dirichlet 划分（见 `data/cifar10.py`）。

**步骤 1：训练 Non-IID FL checkpoint**

```bash
bash original_cifar10_noiid.sh 0.3    # → experiment/fedavg_cifar10_noiid_alpha0.3
bash original_cifar10_noiid.sh 0.5
bash original_cifar10_noiid.sh 0.7
```

**步骤 2：在对应 checkpoint 上跑遗忘**

```bash
# 第 10 个参数为 Dirichlet alpha，第 11 个为 REA_EPOCHS
bash cifa10_ablation_noiid.sh 6 10 0.0001 1 filterbank_core single 0 0.05 0.99 0.3 20
bash cifa10_ablation_noiid.sh 6 10 0.0001 1 filterbank_core single 0 0.05 0.99 0.5 20
bash cifa10_ablation_noiid.sh 6 10 0.0001 1 filterbank_core single 0 0.05 0.99 0.7 20
```

或一键批量：`bash run_ablation_noiid.sh unlearn`

CSV 中 `split=noiid`，`dirichlet_alpha` 填对应 α。预期：FA 仍可接近 0%，RA 可能随 α 下降。


## 3. CIFAR-10 脚本模板

建议保存成：

```bash
cifa10_ablation.sh
```

脚本内容：

```bash
#!/bin/bash

# 跑之前先看 ablation.md。正式消融的 UNLEARN_ROUNDS 固定为 10。
# UNLEARN_EPOCHS 当前 federated delete 流程中不实际控制轮数，保留为兼容参数，默认用 1。

FORGET_CLASSES=${1:-6}
UNLEARN_ROUNDS=${2:-10}
UNLEARN_LR=${3:-0.0001}
UNLEARN_EPOCHS=${4:-1}
ADAPTER_PLACEMENT=${5:-filterbank_core}
DELETE_PROTOCOL=${6:-single}
GPU_ID=${7:-0}
UNLEARN_ALPHA=${8:-0.05}
ETA=${9:-0.99}

ORIG_CKPT_DIR="./experiment/fedavg_cifar10_iid"
UNLEARN_SAVE_DIR="./experiment_unlearn_cifar10_iid"
DATA_DIR="./data"

mkdir -p logs
mkdir -p "${UNLEARN_SAVE_DIR}/patches"
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
LOG_FILE="logs/cifar10_${DELETE_PROTOCOL}_${ADAPTER_PLACEMENT}_${FORGET_CLASSES//,/}_${TIMESTAMP}.log"
PATCH_FILE="${UNLEARN_SAVE_DIR}/patches/cifar10_${DELETE_PROTOCOL}_${ADAPTER_PLACEMENT}_${FORGET_CLASSES//,/}_r${UNLEARN_ROUNDS}_a${UNLEARN_ALPHA}_eta${ETA}_${TIMESTAMP}.pt"

echo "============================================"
echo "SFedHIFI CIFAR-10 Unlearning Ablation"
echo "  Forget classes : ${FORGET_CLASSES}"
echo "  Delete protocol: ${DELETE_PROTOCOL}"
echo "  Adapter place  : ${ADAPTER_PLACEMENT}"
echo "  Unlearn rounds : ${UNLEARN_ROUNDS}"
echo "  Unlearn LR     : ${UNLEARN_LR}"
echo "  Unlearn epochs : ${UNLEARN_EPOCHS} (compat only)"
echo "  Unlearn alpha  : ${UNLEARN_ALPHA}"
echo "  Saliency eta   : ${ETA}"
echo "  FL checkpoint  : ${ORIG_CKPT_DIR}"
echo "  Save dir       : ${UNLEARN_SAVE_DIR}"
echo "  Patch file     : ${PATCH_FILE}"
echo "  GPU            : ${GPU_ID}"
echo "  Log file       : ${LOG_FILE}"
echo "============================================"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate sfedhifi
cd "$(dirname "$0")"

nohup env CUDA_VISIBLE_DEVICES=${GPU_ID} python -u main_unlearning_measure_cifar10.py \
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
    --unlearn_alpha "${UNLEARN_ALPHA}" \
    --topk_layer 4 \
    --eta "${ETA}" \
    --adapter_placement "${ADAPTER_PLACEMENT}" \
    --retain_ratio 0.8 \
    --save_patch "${PATCH_FILE}" \
    > "${LOG_FILE}" 2>&1 &

JOB_PID=$!
echo "Background job started."
echo "  PID : ${JOB_PID}"
echo "  Log : ${LOG_FILE}"
echo "监控进度: tail -f ${LOG_FILE}"
echo "终止任务: kill ${JOB_PID}"
```

如果不想保存 patch，可以删除 `--save_patch "${PATCH_FILE}" \` 这一行。


## 4. 统一 CSV 字段

建议所有实验都填到同一个 CSV。第一列用 `experiment_name` 标记实验名，后面字段统一。

推荐表头：

```csv
experiment_name,split,dirichlet_alpha,forget_classes,delete_protocol,adapter_placement,unlearn_rounds,unlearn_epochs,unlearn_alpha,eta,FA_Union,FA_class_6,FA_class_8,FA_class_9,RA,Global_Acc,MIA_Acc_single,ReA_Last_single,ReA_Scores,ReA_AUC_norm,Adapter_params_dense,Adapter_params_active,Trainable_param_ratio,Active_param_ratio,Adapter_sparsity,Comm_per_round_MB,Total_Comm_MB,Wall_clock_per_round_avg_s,Total_Comp_s,Pre_Eval_GPU_memory_peak_MB,GPU_memory_peak_MB
```

如果要强调 saliency 稀疏性，可以额外加：

```csv
Adapter_params_active,Active_param_ratio,Adapter_sparsity
```

字段说明：

```text
FA_Union
  遗忘类合集上的准确率。越低越好。

FA_class_6 / FA_class_8 / FA_class_9
  每个遗忘类别单独的准确率。没有这个类别就留空。

RA
  retain classes 上的准确率。越高越好。

Global_Acc
  全测试集准确率。越高越好。

MIA_Acc_single / ReA_Last_single
  只建议单类 single 实验填写。多类实验可以留空。

Pre_Eval_GPU_memory_peak_MB
  优先填日志里的 Pre_Eval_GPU_memory_peak_mb，表示进入全局评估前的 GPU 峰值，比全流程 GPU peak 更适合代表 unlearning 阶段显存。
```


## 5. 正式消融实验规划

### 5.1 Adapter placement 消融

目标：比较浅层 filter-bank、深层 filter-bank、全部 filter-bank core 哪个更有效。

跑这三组：

```bash
bash cifa10_ablation.sh 6 10 0.0001 1 filterbank_core single 0 0.05 0.99
bash cifa10_ablation.sh 6 10 0.0001 1 shallow_fb single 0 0.05 0.99
bash cifa10_ablation.sh 6 10 0.0001 1 deep_fb single 0 0.05 0.99
```

不要跑 `all_fb`。当前没有这个接口；如果指的是两个 filter-bank 都挂，那已经是 `filterbank_core`。

CSV 重点看：

```text
experiment_name
adapter_placement
FA_Union
FA_class_6
RA
Global_Acc
MIA_Acc_single
ReA_Last_single
Adapter_params_dense
Trainable_param_ratio
Comm_per_round_MB
Total_Comp_s
Pre_Eval_GPU_memory_peak_MB
```

实验名建议：

```text
placement_filterbank_core
placement_shallow_fb
placement_deep_fb
```


### 5.2 多类同时删除

目标：一次遗忘多个类别，比较联合 patch 和单独 patch 组合。

联合 patch：

```bash
bash cifa10_ablation.sh 6,8 10 0.0001 1 filterbank_core multi_union 0 0.05 0.99
bash cifa10_ablation.sh 6,8,9 10 0.0001 1 filterbank_core multi_union 0 0.05 0.99
```

单独 patch 组合：

```bash
bash cifa10_ablation.sh 6,8 10 0.0001 1 filterbank_core patch_composition 0 0.05 0.99
bash cifa10_ablation.sh 6,8,9 10 0.0001 1 filterbank_core patch_composition 0 0.05 0.99
```

或批量：`bash run_ablation_protocols.sh`

对应关系：

```text
multi_union = 联合 patch，一次训练一个多类 patch
patch_composition = 单独 patch 组合，每个类单独训练 patch 后组合
```

CSV 重点看：

```text
experiment_name
forget_classes
delete_protocol
FA_Union
FA_class_6
FA_class_8
FA_class_9
RA
Global_Acc
Total_Comm_MB
Total_Comp_s
```

实验名建议：

```text
multi_union_6_8
multi_union_6_8_9
patch_composition_6_8
patch_composition_6_8_9
```


### 5.3 顺序删除请求

目标：连续请求忘记两个/三个类，比较 sequential training 和 patch composition。

两类版本：

```bash
bash cifa10_ablation.sh 6,8 10 0.0001 1 filterbank_core sequential_training 0 0.05 0.99
bash cifa10_ablation.sh 6,8 10 0.0001 1 filterbank_core patch_composition 0 0.05 0.99
```

三类版本：

```bash
bash cifa10_ablation.sh 6,8,9 10 0.0001 1 filterbank_core sequential_training 0 0.05 0.99
bash cifa10_ablation.sh 6,8,9 10 0.0001 1 filterbank_core patch_composition 0 0.05 0.99
```

这里不建议默认用 `both`，因为 `both` 会把两种协议都跑在同一个任务里，日志和统计更容易混。正式填表建议分开跑。

CSV 重点看：

```text
experiment_name
forget_classes
delete_protocol
FA_Union
FA_class_6
FA_class_8
FA_class_9
RA
Global_Acc
Comm_per_round_MB
Total_Comm_MB
Wall_clock_per_round_avg_s
Total_Comp_s
```

实验名建议：

```text
sequential_training_6_8
patch_composition_6_8
sequential_training_6_8_9
patch_composition_6_8_9
```

注意：`patch_composition_6_8` 和 `patch_composition_6_8_9` 可以同时用于“多类同时删除”和“顺序删除请求”的对比，不需要重复跑两遍。


### 5.4 Unlearn alpha 消融

目标：验证遗忘强度和保留性能的 trade-off。

固定其他参数，只改第 8 个参数 `UNLEARN_ALPHA`：

```bash
bash cifa10_ablation.sh 6 10 0.0001 1 filterbank_core single 0 0.01 0.99
bash cifa10_ablation.sh 6 10 0.0001 1 filterbank_core single 0 0.05 0.99
bash cifa10_ablation.sh 6 10 0.0001 1 filterbank_core single 0 0.1 0.99
或批量：`bash run_ablation_alpha.sh`

CSV 重点看：

```text
experiment_name
unlearn_alpha
FA_Union
FA_class_6
RA
Global_Acc
MIA_Acc_single
ReA_Last_single
```

实验名建议：

```text
alpha_0.01
alpha_0.05
alpha_0.1
alpha_0.5
```


### 5.5 Saliency ratio eta 消融

目标：验证 saliency mask 选择比例对效果和稀疏性的影响。

固定其他参数，只改第 9 个参数 `ETA`：

```bash
bash cifa10_ablation.sh 6 10 0.0001 1 filterbank_core single 0 0.05 0.90
bash cifa10_ablation.sh 6 10 0.0001 1 filterbank_core single 0 0.05 0.95
bash cifa10_ablation.sh 6 10 0.0001 1 filterbank_core single 0 0.05 0.99
bash cifa10_ablation.sh 6 10 0.0001 1 filterbank_core single 0 0.05 0.995
```

或批量：`bash run_ablation_eta.sh`

CSV 重点看：

```text
experiment_name
eta
Adapter_params_dense
Adapter_params_active
Trainable_param_ratio
Active_param_ratio
Adapter_sparsity
FA_Union
FA_class_6
RA
Global_Acc
```

实验名建议：

```text
eta_0.90
eta_0.95
eta_0.99
eta_0.995
```


### 5.6 通信预算消融

目标：看通信预算增加时，FA/RA/通信量/时间如何变化。这里不是同一次训练的逐轮评估，而是分别用不同 `UNLEARN_ROUNDS` 从原始模型重新跑，因此汇报时建议称为“通信预算消融”。

固定其他参数，只改第 2 个参数 `UNLEARN_ROUNDS`：

```bash
bash cifa10_ablation.sh 6 1 0.0001 1 filterbank_core single 0 0.05 0.99
bash cifa10_ablation.sh 6 2 0.0001 1 filterbank_core single 0 0.05 0.99
bash cifa10_ablation.sh 6 3 0.0001 1 filterbank_core single 0 0.05 0.99
bash cifa10_ablation.sh 6 5 0.0001 1 filterbank_core single 0 0.05 0.99
bash cifa10_ablation.sh 6 7 0.0001 1 filterbank_core single 0 0.05 0.99
bash cifa10_ablation.sh 6 10 0.0001 1 filterbank_core single 0 0.05 0.99
```

CSV 重点看：

```text
experiment_name
unlearn_rounds
FA_Union
FA_class_6
RA
Global_Acc
Comm_per_round_MB
Total_Comm_MB
Wall_clock_per_round_avg_s
Total_Comp_s
```

实验名建议：

```text
round_1
round_2
round_3
round_5
round_7
round_10
```


## 6. 日志里怎么找指标

日志里一般会出现：

```text
Global Unlearning Evaluation (Server-Side)
  FA-Union
  FA_class_6
  FA_class_8
  FA_class_9
  RA (Retain Accuracy)
  Global Test Accuracy
  Pre-eval GPU peak

Unlearning Comm & Comp Measurement Results
  Adapter params (dense)
  Adapter params (active)
  Trainable param ratio
  Active param ratio
  Adapter sparsity
  Comm/round
  Total Comm
  Wall-clock/round avg
  Total Comp
  MIA Accuracy
  ReA (last epoch)
```

优先填 `Pre-eval GPU peak` 到 CSV 的 `Pre_Eval_GPU_memory_peak_MB`。全流程 `GPU memory peak` 容易被 eval / MIA / ReA 抬高，不建议作为主表资源指标。


## 7. MIA / ReA 注意事项

`MIA_Acc_single` 和 `ReA_Last_single` 建议只在单类 `single` 实验中填写。

如果 CIFAR-10 要跑 MIA / ReA，需要在脚本命令里额外加：

```bash
--eval_mia \
--n_shadow 3 \
--n_epochs_attack 30 \
--mia_client_id 0 \
```

多类实验通常可以不填 MIA / ReA。`sequential_training`、`patch_composition` 这些协议分支主要用于删除协议对比和资源统计，一般不继续跑 MIA / ReA。


## 8. 可视化

**自动出图**（推荐）：

```bash
bash run_ablation_collect.sh results/ablation_all.csv figs/ablation
```

`scripts/plot_ablation.py` 会生成：

```text
figs/ablation/alpha_fa_ra_curve.png      # alpha 消融
figs/ablation/eta_pareto.png             # eta vs FA/RA vs active ratio
figs/ablation/placement_comparison.png   # adapter placement 柱状图
figs/ablation/protocol_comparison.png    # 删除协议对比
figs/ablation/rea_curves.png             # ReA 逐 epoch 曲线
figs/ablation/resource_footprint.png     # Comm / Comp / GPU
figs/ablation/noiid_robustness.png       # Non-IID α 曲线（需 noiid 日志）
```

**多数据集**（CIFAR-100 / Fashion-MNIST）：

```bash
bash cifar100_ablation.sh 6 10 0.0001 1 filterbank_core single 0 0.05 0.99 20
bash fashion_ablation.sh 6 10 0.01 1 filterbank_core single 0 0.05 0.99 20
bash run_ablation_sweep.sh cifar100 alpha 0
bash run_ablation_sweep.sh fashion eta 0
```

**手工填表后也可手动画**（备选）：

```text
1. Adapter placement 柱状图
   x = adapter_placement
   y = FA_Union / RA / Global_Acc

2. 多类删除协议对比柱状图
   x = delete_protocol
   y = FA_Union / RA / Global_Acc

3. alpha 曲线
   x = unlearn_alpha
   y = FA_Union / RA

4. eta 曲线
   x = eta
   y = FA_Union / RA / Adapter_sparsity

5. round 收敛曲线
   x = unlearn_rounds
   y = FA_Union / RA / Total_Comm_MB / Total_Comp_s
```

如果做 ReA 曲线或 AUR，建议只选代表性实验，不要所有消融都画。ReA 完整曲线已写入日志和 `ReA_Scores` 字段，由 `collect_ablation_results.py` 自动解析。


## 9. 常见错误

1. 脚本开头不要单独写 `cifa10`、`cifa100`、`fashionmnist` 这种裸字符串，否则 bash 会把它当命令执行。
2. 新实验统一用 `--forget_classes`，不要混用 `--forget_class`。
3. 多类格式写成 `"6,8"` 或 `"6,8,9"`，逗号中间不要加空格。
4. 正式消融的第二个参数通常是 10，也就是 `UNLEARN_ROUNDS=10`。只有通信预算消融会故意改成 1/2/3/5/7/10。
5. 第四个参数 `UNLEARN_EPOCHS` 当前不控制 federated delete 轮数，默认传 1。
6. 先确认 `--ckpt_dir` 下面有 `model/model_m*_latest.pt`。
7. 当前 adapter 消融只有 `filterbank_core`、`shallow_fb`、`deep_fb`，不要写 `all_fb`。
8. `CUDA_VISIBLE_DEVICES=0,1` 不代表代码会自动双卡并行；当前主流程按单进程单卡理解。
