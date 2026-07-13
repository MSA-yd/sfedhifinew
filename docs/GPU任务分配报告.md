# SFedHIFI 消融实验 GPU 任务分配报告

> **修订**：2×RTX 3080（租期 24×7 h = **168 h/卡，合计 336 GPU·h**）+ 2×RTX 5090（**长期**）  
> 项目路径：`/root/sfedhifinew`  
> 数据集主战场：**CIFAR-10**

---

## 1. 资源与角色分工

| 资源 | 数量 | 可用时长 | 建议角色 |
|------|------|----------|----------|
| RTX 3080 | **2** | 168 h/卡 | **IID 消融**（17 个遗忘 job，两卡各跑一条串行队列） |
| RTX 5090 | 2 | 长期 | **Non-IID FL 预训练** + Non-IIID 遗忘 + 5090 空闲时可帮跑 IID |

**原则**

1. **1 GPU : 1 job**（同卡不要并行多个 python 进程）。
2. **5090 优先 Non-IID FL**（500 epoch × 3，最耗时）。
3. **3080 只需 IID checkpoint**，与 5090 FL **可同时进行**。
4. 5090 在 FL 空档可**抢跑**部分 IID single 类 job（见 §3.5，可选）。

---

## 2. 实验总清单（不变）

| 类别 | job 数 |
|------|--------|
| IID 消融（alpha/eta/placement/protocols） | **17** |
| Non-IID FL 预训练 | **3**（5090） |
| Non-IID 遗忘 | **3**（5090） |
| **合计训练 job** | **23** |

公共超参：`UNLEARN_ROUNDS=10`，`REA_EPOCHS=20`，single 类开 `--eval_mia`。  
不做：多 seed、Oracle、更强 MIA、Patch 开关测试。

---

## 3. GPU 任务分配（2×3080 + 2×5090）

### 3.1 总览

```text
时间 T0 ───────────────────────────────────────────────────────►

5090-A (GPU0)  [FL noiid α=0.3]──►[FL α=0.7]──►[noiid unlearn 0.3, 0.5]
5090-B (GPU1)  [FL noiid α=0.5]──────────────►[noiid unlearn 0.7]──►扩展/重跑

3080-A (GPU0)  [alpha×4]──►[placement×3]              ≈ 5–6 h 串行
3080-B (GPU1)  [eta×4]────►[protocols×6]              ≈ 7–8 h 串行  ← 瓶颈

T0 + ~8–10 h   bash run_ablation_collect.sh
```

> 只有 2 张 3080 时，IID 17 个 job **不能四路并行**，墙钟由较慢的 **3080-B（含 6 个协议 job）** 决定，约 **7–8 h**（原 4 卡方案约 3–4 h）。

### 3.2 3080-A（GPU 0）— 7 个 job，偏「单类快 job」

| 顺序 | 模块 | 命令 | job 数 | 累计约 |
|------|------|------|--------|--------|
| 1 | unlearn_alpha | `bash run_ablation_alpha.sh 0` | 4 | 2–2.5 h |
| 2 | adapter placement | `bash run_ablation_placement.sh 0` | 3 | +1.5–2 h |

**说明**：`run_ablation_*.sh` 会在同卡上**串行**提交 nohup job；等上一组脚本里最后一个 job 跑完再开下一组，或分两 day 执行。

### 3.3 3080-B（GPU 1）— 10 个 job，含协议类（慢）

| 顺序 | 模块 | 命令 | job 数 | 累计约 |
|------|------|------|--------|--------|
| 1 | saliency η | `bash run_ablation_eta.sh 1` | 4 | 2–2.5 h |
| 2 | 多类/顺序协议 | `bash run_ablation_protocols.sh 1` | 6 | +4–5 h |

### 3.4 5090-A / 5090-B（与 3080 并行，T0 即开）

| 卡 | 顺序 | 任务 | 命令 |
|----|------|------|------|
| 5090-A | 1 | FL α=0.3 | `bash original_cifar10_noiid.sh 0.3 0` |
| 5090-B | 1 | FL α=0.5 | `bash original_cifar10_noiid.sh 0.5 1` |
| 5090-A | 2 | FL α=0.7 | `bash original_cifar10_noiid.sh 0.7 0` |
| 5090-A | 3 | noiid unlearn α=0.3, 0.5 | `bash cifa10_ablation_noiid.sh ... 0.3 20` 等 |
| 5090-B | 2 | noiid unlearn α=0.7 | `bash cifa10_ablation_noiid.sh ... 0.7 20 1` |

FL 三套齐后也可：`bash run_ablation_noiid.sh unlearn 0`（需改脚本使多 α 分卡，或手动 3 条命令）。

### 3.5 可选：5090 帮 3080 减负

若希望 **Day 1 压到 ~6 h 内**，5090 在 FL 完成后、跑 noiid unlearn 之前，可帮跑 **2–4 个 single 类 job**（例如 α=0.01/0.5 或 placement deep_fb）：

```bash
# 5090-A 上 FL 完成后、noiid 遗忘前
bash cifa10_ablation.sh 6 10 0.0001 1 filterbank_core single 0 0.01 0.99 20
```

3080 上对应 job **跳过**，避免重复。5090 跑 IID 与 3080 无冲突。

---

## 4. 时间线（2×3080 版）

### Phase 0：环境（0.5 h）

```bash
cd /path/to/sfedhifinew
source ~/anaconda3/etc/profile.d/conda.sh && conda activate sfedhifi
ls experiment/fedavg_cifar10_iid/model/model_m*_latest.pt
pkill -f main_unlearning_measure_cifar10 || true
mkdir -p logs results figs/ablation
```

### Phase 1：T0 同时启动（4 条队列）

```bash
# === 5090 ===
bash original_cifar10_noiid.sh 0.3 0    # 5090-A
bash original_cifar10_noiid.sh 0.5 1    # 5090-B

# === 3080（仅 2 张）===
bash run_ablation_alpha.sh 0            # 3080-A：完成后接 placement
bash run_ablation_eta.sh 1              # 3080-B：完成后接 protocols
```

**3080-A 上 alpha 的 4 个 job 全部结束后再执行：**

```bash
bash run_ablation_placement.sh 0
```

**3080-B 上 eta 的 4 个 job 全部结束后再执行：**

```bash
bash run_ablation_protocols.sh 1
```

> 判断 job 是否跑完：`ps aux | grep main_unlearning` 为空，且对应 log 末尾有 `Comp_Ulearn`。

### Phase 2：5090 Non-IID 收尾（T0 + 2~4 h，与 3080 重叠）

见 §3.4。

### Phase 3：汇总（全部日志就绪）

```bash
bash run_ablation_collect.sh
```

### Phase 4：3080 租期余量（2×168 h ≈ **336 GPU·h**）

必做约消耗 **~18–22 GPU·h**，仍余 **~310+ GPU·h** 可跑：

1. rounds 通信预算消融（6 job，~6 h 单卡）  
2. CIFAR-100 / Fashion 全套（各 ~17 job，建议 5090 训 FL + 3080 遗忘）  
3. 失败重跑  

---

## 5. 耗时预算（修订）

| 阶段 | 资源 | 墙钟 |
|------|------|------|
| IID ×17 | 2×3080 并行 | **7–8 h**（瓶颈 3080-B） |
| Non-IID FL ×3 | 2×5090 | 2–3 h（与上重叠） |
| Non-IID unlearn ×3 | 2×5090 | 1–1.5 h |
| collect | CPU | 0.1 h |
| **CIFAR-10 必做合计** | | **约 8–10 h** |

| 资源 | 必做 GPU·h | 租期/可用 | 余量 |
|------|------------|-----------|------|
| 2×3080 | ~18–22 | 336 | **~314 GPU·h** |
| 2×5090 | ~8–12 | 长期 | 扩展/重跑 |

**结论**：2 张 3080 **足够**完成 CIFAR-10 主表，但 Day 1 墙钟比 4 卡方案**长约一倍**；**优先保证 3080-B 的 protocols 队列跑完**。

---

## 6. Job-ID → GPU 对照（2×3080）

| JobID | GPU | 模块 |
|-------|-----|------|
| A1–A4 | 3080-A | alpha 0.01/0.05/0.1/0.5 |
| P1–P3 | 3080-A | placement core/shallow/deep |
| E1–E4 | 3080-B | eta 0.90/0.95/0.99/0.995 |
| R1–R6 | 3080-B | protocols ×6 |
| N0–N2, U1–U3 | 5090 | Non-IID FL + unlearn |

---

## 7. 3080 租期 D1–D7（2 卡）

| 天 | 3080-A (GPU0) | 3080-B (GPU1) |
|----|---------------|---------------|
| **D1** | alpha → placement | eta → protocols |
| D2 | rounds 1,2,3,5 | rounds 7,10 + 重跑 |
| D3 | CIFAR-100 alpha+placement | CIFAR-100 eta+protocols |
| D4 | Fashion alpha+placement | Fashion eta+protocols |
| D5–D7 | 失败重跑 / buffer | 同左 |

5090：D2+ 跑 CIFAR-100 FL；3080 只做遗忘。

---

## 8. 风险（2×3080 特有风险）

| 风险 | 应对 |
|------|------|
| **3080-B 过慢** | D1 只跑 eta+protocols；alpha/placement 放 3080-A 或 5090 帮跑 |
| 同卡多 job 并行 | `run_ablation_*.sh` 会连续 nohup；**等前一批结束再开下一批** |
| 租期只有 2 卡 | **D1 必须开跑**；扩展实验放 D2+ |

---

## 9. 一键命令（2×3080）

```bash
# T0 — 5090
bash original_cifar10_noiid.sh 0.3 0
bash original_cifar10_noiid.sh 0.5 1

# T0 — 3080（2 卡）
bash run_ablation_alpha.sh 0      # 3080-A；结束后再 run_ablation_placement.sh 0
bash run_ablation_eta.sh 1        # 3080-B；结束后再 run_ablation_protocols.sh 1

# 收尾
bash run_ablation_collect.sh
```

---

**报告版本**：2026-07-12（修订 v2：2×3080）  
**上一版**：4×3080 方案见 git 历史或自行对比 §5 墙钟差异。
