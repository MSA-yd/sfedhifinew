# SFedHIFI-SNN: Federated Class Unlearning via Spike Saliency

![Python](https://img.shields.io/badge/python-3.9-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2-red)
![SpikingJelly](https://img.shields.io/badge/SpikingJelly-latest-green)

**SFedHIFI-SNN Unlearning** — a bypass-decoupled machine unlearning framework for
SNN-based federated learning systems. Built on top of
[SFedHIFI: Fire Rate-Based Heterogeneous Information Fusion for Spiking Federated Learning](https://arxiv) (AAAI 2026).

---

## Table of Contents

- [Quick Start](#quick-start)
- [Overview](#overview)
- [Current Unlearning Interfaces](#current-unlearning-interfaces)
- [Core Algorithm: Dual-Objective Temporal Training](#core-algorithm-dual-objective-temporal-training)
- [Architecture](#architecture)
- [Usage](#usage)
- [Comm & Comp Measurement](#comm--comp-measurement)
- [Resource-Friendly Metrics](#resource-friendly-metrics)
- [MIA Evaluation](#mia-evaluation)
- [Relearning Attack (ReA)](#relearning-attack-rea)
- [Unlearning Quality Assessment: FA/RA/ReA/MIA Dashboard](#unlearning-quality-assessment)
- [Project Structure](#project-structure)
- [Unlearning Module Details](#unlearning-module-details)
- [Configuration Reference](#configuration-reference)
- [Weight Saving \& Checkpoints](#weight-saving--checkpoints)
- [Logging](#logging)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

---

## Quick Start

### 1. Train or Prepare an FL Checkpoint

All unlearning experiments start from a frozen FL checkpoint. The loader expects
multi-scale model files named:

```text
{ckpt_dir}/model/model_m0_latest.pt   # fraction 0.25
{ckpt_dir}/model/model_m1_latest.pt   # fraction 0.5
{ckpt_dir}/model/model_m2_latest.pt   # fraction 0.75
{ckpt_dir}/model/model_m3_latest.pt   # fraction 1.0
```

Typical checkpoint directories used by the current scripts:

```text
Fashion-MNIST: ./experiment/test or ./experiment/fedavg_fashion_mnist_iid
CIFAR-10:      ./experiment/fedavg_cifar10_iid
CIFAR-100:     ./experiment/fedavg_cifar100_iid
```

### 2. Fashion-MNIST Unlearning + MIA

Fashion-MNIST uses `main_unlearning_measure.py` with `spiking_cnn_flanc`.
For a single forget class with MIA/ReA, keep `delete_protocol=single`; the
sequential/composition protocols return early for protocol comparison.

```bash
env CUDA_VISIBLE_DEVICES=1 RUN_MIA=1 python main_unlearning_measure.py \
    --dir_data ./data \
    --data_train fashionmnist \
    --data_test fashionmnist \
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
    --lr 0.01 \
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
    --forget_classes 6 \
    --delete_protocol single \
    --adapter_placement filterbank_core \
    --unlearn_rounds 1 \
    --unlearn_epochs 10 \
    --unlearn_lr 0.01 \
    --unlearn_wd 1e-4 \
    --topk_layer 4 \
    --eta 0.99
```

### 3. CIFAR-10 / CIFAR-100 Multi-Class Unlearning

The CIFAR measurement entry points share the same protocol interface:

```bash
# CIFAR-10 examples (use cifa10_ablation.sh)
bash cifa10_ablation.sh 6,8 10 0.0001 1 filterbank_core multi_union
bash cifa10_ablation.sh 6,8 10 0.0001 1 filterbank_core sequential_training
bash cifa10_ablation.sh 6,8 10 0.0001 1 filterbank_core patch_composition

# Or batch all protocol comparisons:
bash run_ablation_protocols.sh
```

Manual CIFAR-100 command:

```bash
python main_unlearning_measure_cifar100.py \
    --dir_data ./data \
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
    --save ./experiment_unlearn_cifar100_iid \
    --ckpt_dir ./experiment/fedavg_cifar100_iid \
    --resume latest \
    --unlearn \
    --forget_classes 6,8,9 \
    --delete_protocol multi_union \
    --adapter_placement filterbank_core \
    --unlearn_rounds 1 \
    --unlearn_epochs 1 \
    --unlearn_lr 0.0001 \
    --unlearn_wd 1e-4 \
    --unlearn_alpha 0.05 \
    --topk_layer 4 \
    --eta 0.99
```

### 4. Adapter Placement Ablation

Run the same forget request with different placement choices:

```bash
--adapter_placement shallow_fb       # only filter_bank_1
--adapter_placement deep_fb          # only filter_bank_2
--adapter_placement filterbank_core  # all filter-bank adapter sites
```

Aliases are also accepted: `shallow`, `deep`, and `original`.

---

## Overview

This project has two main components:

### SFedHIFI (Federated Learning)

Enables heterogeneous SNN clients (varying model scales: 25%, 50%, 75%, 100% width)
to collaboratively train via **channel-wise Tucker decomposition** and **shared filter banks**.

Key properties:
- Cross-scale knowledge aggregation through shared orthogonal filter banks
- Tucker decomposition on the server side; clients reconstruct full-scale models
- SNN neurons (LIFNode/IFNode from SpikingJelly), multi-step forward (T time steps)
- TET (Temporal Efficient Training) loss

### SFedHIFI-SNN Unlearning (Federated Class Unlearning)

A **bypass-decoupled** unlearning framework for post-FL class-level forgetting. After FL
training, when specific knowledge must be removed across all clients (GDPR compliance),
the unlearning process runs federated class unlearning — each client trains its own
sparse adapter locally, and the server aggregates them via scale-wise FedAvg.

Design philosophy:
- **All modifications are adapter patches on a frozen backbone** — the FL-trained backbone is never modified during unlearning
- **Federated** — clients train locally, server aggregates via scale-wise adapter FedAvg
- **Sparse** — only ~1% of channels per layer are modified (controlled by η=0.99)
- **Efficient** — total Comp ≈ 217s, total Comm ≈ 5.5MB for 10 rounds (Fashion-MNIST)

---

## Current Unlearning Interfaces

The current code supports single-class, multi-class, sequential-request, and
patch-composition unlearning through one shared interface.

### Forget-Class Interface

Use `--forget_classes` for both single-class and multi-class requests:

```bash
--forget_classes 6
--forget_classes 6,8
--forget_classes 6,8,9
```

`--forget_class` is still accepted as a legacy fallback, but `--forget_classes`
is preferred for all new experiments. Internally, the list is parsed by
`parse_forget_classes()` in `unlearning/unlearning_trainer.py`, deduplicated,
and used by data splitting, server-side FA/RA evaluation, and per-class FA logs.

### Delete Protocols

| `--delete_protocol` | Meaning | Main Use |
|---|---|---|
| `single` | One standard class-unlearning request. Can still receive one class through `--forget_classes 6`. | Single-class baseline, MIA/ReA-compatible path |
| `multi_union` | One joint request with all classes removed together. | Multi-class simultaneous deletion / joint patch |
| `sequential_training` | Forget requested classes one by one while continuing the same adapters. | Sequential deletion requests |
| `patch_composition` | Train one independent patch per class from the same original checkpoint, then compose patches. | Patch composition vs joint/sequential comparison |
| `both` | Run `patch_composition`, restore, then run `sequential_training` and report both. | Direct protocol comparison |

For MIA/ReA runs, prefer `single` or `multi_union`. The protocol comparison
branches (`sequential_training`, `patch_composition`, `both`) return after
protocol evaluation and resource reporting.

### Patch Composition

Independent patches are stored in memory as aggregated adapter states:

```text
patch_states = [
    {scale: {filter_bank_name: Af_tensor}},  # class 6
    {scale: {filter_bank_name: Af_tensor}},  # class 8
    ...
]
```

Composition rules:

| `--composition_rule` | Operation |
|---|---|
| `sum` | Elementwise sum of independent patches |
| `mean` | Elementwise average |
| `scaled_sum` | Elementwise sum multiplied by `--composition_scale` |

### Adapter Placement

Adapters are currently implemented for FLANC filter-bank layers, not arbitrary
ordinary convolution/linear layers.

| `--adapter_placement` | Fashion-MNIST (`spiking_cnn_flanc`) | CIFAR-10/100 (`spiking_resnet_flanc`) |
|---|---|---|
| `shallow_fb` | `filter_bank_1` | all `*.filter_bank_1` in ResNet blocks |
| `deep_fb` | `filter_bank_2` | all `*.filter_bank_2` in ResNet blocks |
| `filterbank_core` | `filter_bank_1`, `filter_bank_2` | all `layer{1..4}.{0,1}.filter_bank_{1,2}` |

Aliases: `shallow -> shallow_fb`, `deep -> deep_fb`, `original -> filterbank_core`.

### Dataset-Specific Weight Sites

Checkpoint files are loaded from:

```text
{ckpt_dir}/model/model_m{scale_id}_{resume}.pt
```

With `--fraction_list 0.25,0.5,0.75,1`, the scale ids are:

```text
model_m0_* -> 0.25
model_m1_* -> 0.5
model_m2_* -> 0.75
model_m3_* -> 1.0
```

Runtime adapter weights `Af` are not loaded from disk. They are initialized as
`zeros_like(original_filter_bank)` and trained locally; only `Af` is uploaded,
aggregated, downloaded, and composed.

---

## Core Algorithm: Dual-Objective Temporal Training

This is the heart of the unlearning framework — **Stage 3 (BPTT Temporal Training)**.
The key innovation is a **dual-objective攻防联合训练** mechanism that simultaneously
executes two opposing tasks within a single forward pass.

### 1. Defense: Retain Knowledge on D_r

```python
outputs_r = model(img_r)
loss_retain = TETLoss(outputs_r, label_r)
```

**D_r loss** uses TET (Temporal Efficient Training) loss computed across all T time steps:

$$L_{retain} = \frac{1}{T} \sum_{t=1}^{T} CE(output_t, y)$$

This ensures the adapter learns to **preserve** correct predictions on retained data.

### 2. Offense: Suppress Target Class on D_f

```python
probs_f = F.softmax(outputs_f.mean(0), dim=1)
target_probs = probs_f.gather(1, label_f.unsqueeze(1))
loss_forget = torch.mean(target_probs)
total_loss = loss_retain + alpha * loss_forget
```

**D_f loss** is a **direct probability suppression** attack:

1. Forward pass the forget data through the model
2. Compute softmax probability across all C classes
3. Extract the probability assigned to the **true forget class** via `gather`
4. Minimize this probability → forces the model to assign near-zero probability to the target class

The optimizer's gradient flows back through the sparse adapter, which learns compensatory
currents that suppress the target class's activation without disrupting other classes.

### 3. Joint Optimization

```python
alpha = 3.0  # attack intensity
total_loss = loss_retain + alpha * loss_forget
total_loss.backward()
```

**α controls the trade-off:**

| α value | D_f acc | D_r acc | global_test_acc |
|---------|---------|---------|-----------------|
| α=10.0 (aggressive) | ↓↓ lower | ↓ may collapse | ↓ at risk |
| α=3.0 (balanced) | ↓ moderate | ✓ stable | ✓ stable |
| α=0.5 (gentle) | ↑ higher | ↑↑ stable | ✓ stable |

### 4. Complete Training Dynamics

```
For each batch (simultaneously):
    ┌─────────────────────────────────────────┐
    │  D_r forward → loss_retain → KEEP     │
    │         ↑ gradient: push correct class probability UP
    │                                              │
    │  D_f forward → loss_forget → BURY          │
    │         ↑ gradient: push target class probability → 0
    │                                              │
    │  joint backward: loss_retain + α*loss_forget
    └─────────────────────────────────────────────┘
              ↓
    Sparse adapter A^f learns to:
      - Generate compensatory currents that suppress target class
      - Preserve correct responses for retained classes
```

### 5. Why This Works

- **Targeted attack**: `gather` precisely extracts the forget class's probability — the optimizer has a direct signal to suppress it
- **Non-destructive**: Backbone weights are frozen; only the sparse adapter A^f changes — the model's fundamental capabilities on D_r remain intact
- **Sparse efficiency**: Only ~1% of channels (η=0.99) are trained, preventing overfitting to the forget data
- **Soft reset preservation**: `v_reset=None` maintains temporal residual U(t) across time steps, allowing the SNN to learn long-range compensatory patterns

---

## Architecture

### FL System

```
Server (Tucker Aggregation)
        │
        ▼
   Tucker Core ── shared across all model scales
        │
        ▼ (broadcast)
  ┌─────┬─────┬─────┬─────┐
  │ 25% │ 50% │ 75% │ 100%│  ← heterogeneous Spiking ResNet/CNN
  └─────┴─────┴─────┴─────┘
        │
        ▼
  Filter Bank (shared, orthogonal)
        │
        ▼
  conv_basis → DecomBlock → conv → IFNode/LIFNode → conv → ...
```

### CNN_FLANC Model (`spiking_cnn_flanc.py`)

Primary SNN model with filter bank decomposition:

```
Input (1ch, 28x28)
  → head: Conv2d(1→64, 3x3)
  → sn1: IFNode (v_threshold=0.5)
  → conv1: DecomBlock
  │    └─ conv_basis (filter_bank_1) → IFNode → conv(→out_1 channels)
  │         filter_bank_1: [m1, n1, 3, 3] where m1=128*n_basis, n1=64*basis_fraction
  → sn2: IFNode
  → pool1: MaxPool2d(2)
  → conv2: DecomBlock
  │    └─ conv_basis (filter_bank_2) → IFNode → conv(→out_2 channels)
  │         filter_bank_2: [m2, n2, 3, 3] where m2=128*n_basis, n2=128*basis_fraction
  → sn3: IFNode
  → pool2: MaxPool2d(2)
  → flatten
  → classifier: Linear(out_2*7*7 → 10)
  → sn4: IFNode
Output: [T, B, 10]  (T timesteps)
```

Filter bank decomposition stores a **low-rank** representation:
- `filter_bank` shape: `[n_basis * out_channels, basis_size * in_channels, 3, 3]`
- But stored as `[m, n, 3, 3]` where `m << mn` for massive parameter savings

Each fraction `f` in `fraction_list` controls output channel count: `out_ch = round(128 * f)`. Models at different budgets share the same `filter_bank_1` and `filter_bank_2` but differ in how many channels are projected from them.

### Unlearning 4-Stage Pipeline

```
Pre-trained FL Backbone W_b (frozen)
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│ Stage 1: Adaptive Spike Saliency Localization                  │
│   NeuronFireRateHook → per-channel firing rates on D_f        │
│   adaptive_saliency_mask() → top η% mass → binary mask S      │
└───────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│ Stage 2: Sparse Adapter Injection                              │
│   FLANCFILTERBankAdapter: W_b + A^f ⊙ S                       │
│   Dynamic forward-pre hook replaces filter_bank in-place       │
│   Backbone frozen; only A^f is trainable                       │
│   Gradient masking: ∇A^f = ∇A^f ⊙ S  (no gradient at S=0)      │
└───────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│ Stage 3: Dual-Objective Temporal Training (D_r + D_f jointly) │
│   D_r: TET Loss → preserve correct predictions                │
│   D_f: Direct probability suppression → bury target class     │
│   total_loss = loss_retain + α * loss_forget                  │
│   ATan surrogate gradient (softens step function)             │
│   Soft reset (v_reset=None) preserves temporal residual        │
└───────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│ Stage 4: Inference Engine                                      │
│   apply_patch()    → A^f active → D_f suppressed             │
│   remove_patch()   → A^f zeroed → backbone fully restored     │
│   export_patch()   → save A^f independently of backbone       │
└───────────────────────────────────────────────────────────────┘
```

---

## Usage

For the AAAI strong-submission experiment suite, see
`docs/strong_submission_experiments.md`. It documents the non-overwriting
`results/<dataset>/<partition>/<method>/<protocol>/scale_<scale>/seed_<seed>/`
layout, P0 four-GPU scheduler, summary generation, figure generation, CRIA vs
true MIA, ReA, and communication audit workflow.

### Running Federated Class Unlearning

```bash
# Single-class request, filter-bank core adapters
python main_unlearning.py \
    --resume latest \
    --unlearn \
    --forget_classes 6 \
    --delete_protocol single \
    --adapter_placement filterbank_core \
    --unlearn_rounds 10 \
    --eval_unlearned

# Multi-class joint request
python main_unlearning_measure_cifar10.py \
    --ckpt_dir ./experiment/fedavg_cifar10_iid \
    --resume latest \
    --unlearn \
    --forget_classes 6,8,9 \
    --delete_protocol multi_union \
    --adapter_placement filterbank_core \
    --unlearn_rounds 1

# Sequential deletion request
python main_unlearning_measure_cifar10.py \
    --ckpt_dir ./experiment/fedavg_cifar10_iid \
    --resume latest \
    --unlearn \
    --forget_classes 6,8,9 \
    --delete_protocol sequential_training \
    --adapter_placement filterbank_core \
    --unlearn_rounds 1
```

The unlearning process:
1. Each client runs Stage 1+2 locally (saliency localization + adapter injection)
2. Per communication round: all clients run Stage 3 for 1 epoch, server aggregates adapters
3. After all rounds: server evaluates global FA / RA / Global Test Acc
4. For protocol branches, the script also reports resource metrics and writes a protocol resource file

### Evaluating

```bash
# Evaluate unlearned mode (patch active, D_f suppressed)
python main_unlearning.py \
    --resume latest \
    --forget_classes 6 \
    --eval_unlearned
```

Evaluation metrics:
1. **FA (Forget Accuracy)** — accuracy on forget class D_f (goal: near random = ~10%)
2. **RA (Retain Accuracy)** — accuracy on retain classes D_r (goal: ~85%)
3. **Global Test Acc** — accuracy on full test set (goal: ~80%)

### MIA Evaluation

```bash
# SFedHIFI unlearning MIA (Shadow Model Attack)
env CUDA_VISIBLE_DEVICES=1 RUN_MIA=1 python main_unlearning_measure.py \
    --ckpt_dir ./experiment/test \
    --resume latest \
    --unlearn \
    --forget_classes 6 \
    --delete_protocol single \
    --adapter_placement filterbank_core \
    --unlearn_rounds 1
```

For MIA/ReA, use `single` for one class. The sequential/composition protocol
branches are intended for deletion-request comparison and return before MIA/ReA.

### Saving Results / Exporting Patches

```bash
python main_unlearning.py \
    --resume latest \
    --forget_classes 6 \
    --unlearn --unlearn_rounds 10 \
    --save_patch "./experiment/test/patch_class6.pt"
```

In the current `main_unlearning.py` path, `--save_patch` saves the final result
dictionary:

```python
{
    'FA': float,              # Forget Accuracy
    'RA': float,              # Retain Accuracy
    'Global_Test_Acc': float, # Global Test Accuracy
}
```

The lower-level `UnlearningInferenceEngine.export_patch(path)` API can export
actual adapter payloads (`Af`, saliency masks, and backup state), but the main
federated measurement scripts primarily report metrics and resource files.

---

## Comm & Comp Measurement

The measurement entry points instrument federated unlearning with communication,
wall-clock, adapter-parameter, trainable-ratio, and GPU-memory metrics.

Entry points:

```text
main_unlearning_measure.py           # Fashion-MNIST / generic path
main_unlearning_measure_cifar10.py   # CIFAR-10 path
main_unlearning_measure_cifar100.py  # CIFAR-100 path
```

### What is Measured

| Metric | Definition | Measurement Method |
|---|---|---|
| **Comp_Ulearn** | Total unlearning wall-clock time | Stage 1+2 + per-round Stage 3 + final aggregation/eval |
| **Comm_Ulearn** | Total adapter upload/download volume | dense `Af` size × `n_agents` × 2 × rounds |
| **Comm/round** | Federated adapter traffic per round | dense `Af` upload + download |
| **Wall-clock/round** | Per-round Stage 3 wall-clock | max client epoch time, approximating parallel FL |
| **GPU memory peak** | Peak CUDA allocated memory | `torch.cuda.max_memory_allocated()` |

For `single` and `multi_union`, per-round wall-clock is measured directly in
the manual loop. For `sequential_training`, `patch_composition`, and `both`,
the protocol branch reports total wall-clock and an approximate wall-clock per
training round.

### Output Files

For `single` / `multi_union`:

```text
Fashion-MNIST: {checkpoint.dir}/unlearning_comm_comp.txt
CIFAR-10:      {checkpoint.dir}/unlearning_comm_comp_cifar10.txt
CIFAR-100:     {checkpoint.dir}/unlearning_comm_comp_cifar100.txt
```

For protocol branches (`sequential_training`, `patch_composition`, `both`):

```text
Fashion-MNIST: {checkpoint.dir}/unlearning_resource_protocol.txt
CIFAR-10:      {checkpoint.dir}/unlearning_resource_protocol_cifar10.txt
CIFAR-100:     {checkpoint.dir}/unlearning_resource_protocol_cifar100.txt
```

---

## Resource-Friendly Metrics

The current implementation reports a resource footprint table in stdout and in
the result files:

| Metric | Purpose |
|---|---|
| `Full_model_params` / `Full_model_size_mb` | Reference size of the frozen backbone |
| `Adapter_layers` | Number of filter-bank adapter sites selected |
| `Adapter_params_dense` | Dense trainable `Af` parameter count |
| `Adapter_params_active` | Saliency-active adapter entries after mask broadcast |
| `Adapter_size_dense_mb` | Actual dense adapter payload currently communicated |
| `Adapter_size_active_mb` | Sparse active-patch payload, useful as a compression lower bound |
| `Trainable_param_ratio` | `Adapter_params_dense / Full_model_params` |
| `Active_param_ratio` | `Adapter_params_active / Full_model_params` |
| `Adapter_sparsity` | `1 - active / dense` |
| `GPU_memory_peak_mb` | Peak allocated GPU memory during the measured run |

The full-model estimate adds back each adapter's `_backup_fb`, because the
filter-bank adapter replaces original filter-bank `Parameter`s with tensors at
runtime. This avoids under-counting the original frozen model.

Example log block:

```text
── Resource Footprint ──
Adapter layers:          16
Full model params:       ...
Adapter params (dense):  ...
Adapter params (active): ...
Trainable param ratio:   ...
Active param ratio:      ...
Adapter sparsity:        ...
GPU memory peak:         ... MB

── Communication (Comm) ──
Adapter size: ...
Comm/round:  ...
Total Comm:  ...
```

These metrics are intended to support the resource-friendly claim: the
unlearning update is a small adapter patch over a frozen FL checkpoint, and the
federated communication payload is `Af`, not the full model.

---

## MIA Evaluation

We evaluate membership inference attack resistance using the **Shadow Model Attack** protocol, following the class-level evaluation framework. The attack model (FCNet) is trained to distinguish forget-class outputs from retain-class outputs based on the target model's logits.

### Protocol

```
1. Train 3 shadow models under identical unlearning settings
2. Collect logits from both shadow and target (unlearned) models
   — All 10 classes from train + test set, merged
3. Label:  forget_class → y=0,  other classes → y=1
4. 1:1 balance between y=0 and y=1
5. 50/50 split: FCNet train (attack) / FCNet test (evaluate)
6. Report balanced MIA accuracy (random baseline = 50%)
```

### Results

| Model | FA | RA | MIA Acc | Gap vs Oracle |
|-------|----|----|---------|---------------|
| **Random** | — | — | — | 50.00% | — |
| **Retrain (Oracle)** | 0.00% | 95.51% | **81.47%** | baseline |
| **SFedHIFI Unlearned** | 0.00% | 87.82% | **80.69%** | −0.78% |

> The Retrain Oracle baseline measures the MIA signal on a model that has **never seen** the forget class. The fact that SFedHIFI's MIA (80.69%) is only **0.78% below** the oracle (81.47%) demonstrates near-optimal membership leakage suppression — while using only a **sparse adapter patch** rather than full retraining.

### Run

```bash
# MIA on SFedHIFI unlearned model
env CUDA_VISIBLE_DEVICES=1 RUN_MIA=1 python main_unlearning_measure.py \
    --ckpt_dir ./experiment/test \
    --resume latest \
    --unlearn \
    --forget_classes 6 \
    --delete_protocol single \
    --adapter_placement filterbank_core \
    --unlearn_rounds 1
```

Results are saved under the unlearned experiment directory, e.g.
`experiment/test_unlearned/MIA_results/`. The current helper is intended for
single-class MIA/ReA; multi-class runs skip these helpers and still report
FA/RA/global/resource metrics.

---

## Relearning Attack (ReA)

The **Relearning Attack** measures whether the unlearned model still "remembers" the forget class by attempting to re-learn it via fine-tuning. Unlike MIA which probes the model's confidence distribution, ReA directly trains on D_f and measures how quickly accuracy recovers.

### Why ReA?

- MIA tells you whether the model **exposes membership signals** (confidence, loss)
- ReA tells you whether the model still **encodes enough knowledge** to quickly reconstruct the forget class

A well-unlearned model should show ReA curves that **converge slowly and plateau at low accuracy** — comparable to an oracle that never learned the class.

### Protocol

```
1. Load the target model (SFedHIFI unlearned or Retrain Oracle)
2. Fine-tune on forget-class training data D_f for N epochs (default: 5)
3. After each epoch: evaluate accuracy on D_f test set
4. Compare ReA curves:
   - Oracle baseline: should be very low at epoch 1, rises gradually
   - SFedHIFI unlearned: if well-unlearned, curve should track oracle closely
```

### Run

```bash
# ReA on SFedHIFI unlearned model (integrated in main_unlearning_measure.py Phase 4)
env CUDA_VISIBLE_DEVICES=1 RUN_MIA=1 python main_unlearning_measure.py \
    --ckpt_dir ./experiment/test \
    --resume latest \
    --unlearn \
    --forget_classes 6 \
    --delete_protocol single \
    --adapter_placement filterbank_core \
    --unlearn_rounds 1
```

### Expected Results

| Model | ReA Epoch 1 | ReA Epoch 5 | Interpretation |
|-------|------------|-------------|----------------|
| **Retrain Oracle** | ~10–20% | ~40–60% | Never learned class 6 |
| **SFedHIFI Unlearned** | ~10–20% | ~40–60% | Knowledge erased |
| **Bad Unlearning** | >50% | >80% | Class 6 still easily recoverable |

---

## Unlearning Quality Assessment

For a complete picture of single-class unlearning quality, run
`main_unlearning_measure.py` with `RUN_MIA=1`, `--delete_protocol single`, and
one forget class. For multi-class and protocol-comparison runs, use the same
measurement scripts but focus on FA/RA/global accuracy and resource metrics.

| Metric | Full Name | Goal | Measured By |
|--------|-----------|------|-------------|
| **FA** | Forget Accuracy | ~10% (random) | `main_unlearning_measure.py` |
| **RA** | Retain Accuracy | ~85%+ | `main_unlearning_measure.py` |
| **Global Test Acc** | Full Test Accuracy | ~80%+ | `main_unlearning_measure.py` |
| **MIA Acc** | Membership Inference Attack | ~50% (random) | `main_unlearning_measure.py` with `RUN_MIA=1` |
| **ReA** | Relearning Attack | Tracks oracle | `main_unlearning_measure.py` with `RUN_MIA=1` |

A strong unlearning result shows:
- **FA ≈ 10%** (forget class suppressed to near-random)
- **RA ≈ original level** (retained classes preserved)
- **MIA ≈ 50%** (membership signals indistinguishable from non-members)
- **ReA ≈ Oracle** (cannot re-learn the class faster than a model that never saw it)

---

## Project Structure

```
SFedHIFIUL/
├── main_FL.py                    # FL training entry point
├── main_FL_dr.py                 # FL training with pre-partitioned Dr data
├── main_unlearning.py             # Unlearning entry point
├── main_unlearning_measure.py     # Fashion-MNIST/generic unlearning metrics + MIA/ReA
├── main_unlearning_measure_cifar10.py   # CIFAR-10 unlearning metrics and delete protocols
├── main_unlearning_measure_cifar100.py  # CIFAR-100 unlearning metrics and delete protocols
├── run_unlearning_model.sh        # Example CIFAR-10/CIFAR-100 unlearning scripts
├── test_original_dr_df.py        # Original FL model accuracy on DR/DF/Full (Fashion-MNIST)
├── test_original_all_metrics.py  # Original baseline full metrics: FA/RA/MIA (CIFAR-10)
├── test_retrain_all_metrics.py   # Retrained Oracle full metrics: FA/RA/MIA/ReA (CIFAR-10)
├── test_retrain_all_metrics_cifar100.py  # Retrained Oracle full metrics: FA/RA/MIA/ReA (CIFAR-100)
│
├── model/
│   ├── agent_federation.py       # SFedHIFI agent (multi-scale, patch save/load)
│   ├── agent_federation_classic.py  # Classic FL (FedAvg/FedProx/FedNova)
│   ├── agent_federation_ann.py   # ANN variant agent
│   ├── spiking_cnn_flanc.py      # CNN_FLANC SNN model (1/4/5-layer, main unlearning model)
│   ├── spiking_resnet_flanc.py   # SpikingResNet + FLANC filter banks
│   ├── spiking_resnet.py         # Base SpikingResNet
│   ├── spiking_cnn.py            # Spiking CNN (plain)
│   ├── spiking_lif_svhn.py       # LIF-based SNN for SVHN
│   ├── spiking_resnet_svhn.py    # ResNet SNN for SVHN
│   ├── common.py                 # Shared components (DConv2d, init, hooks)
│   └── utility.py                # Model decomposition/compression utilities
│
├── data/                         # Dataset loaders
│   ├── __init__.py               # Dispatcher
│   ├── fashionmnist.py           # Fashion-MNIST (IID / non-IID Dirichlet)
│   ├── cifar10.py                # CIFAR-10
│   ├── cifar100.py               # CIFAR-100
│   ├── svhn.py                   # SVHN
│   └── ...
│
├── loss/                         # Loss functions
│   └── __init__.py               # TETLoss, SNN_loss, Loss
│
└── unlearning/                   # SFedHIFI-SNN Unlearning Module
    ├── __init__.py               # Public API
    ├── saliency.py               # Stage 1: fire-rate saliency computation
    ├── sparse_adapter.py         # Stage 2: sparse adapter (FLANCFILTERBankAdapter)
    ├── temporal_trainer.py       # Stage 3: dual-objective BPTT training
    ├── inference_engine.py       # Stage 4: plug-and-play inference, patch I/O
    ├── agent_unlearning.py       # Orchestrator (SFedHIFIUnlearningAgent)
    └── unlearning_trainer.py    # UnlearningTrainer (data split, evaluation)
```

---

## Unlearning Module Details

### Stage 1 — Adaptive Spike Saliency Localization (`saliency.py`)

**Goal**: Identify which neurons/channels are most critical for the forget data D_f.

**Mechanism**:

1. `NeuronFireRateHook` registers forward hooks on all `IFNode`/`LIFNode` modules
2. Runs all D_f batches through the model; each hook accumulates per-channel spike counts
3. Reduces spike tensor to per-channel firing rate:

   | Tensor shape | Reduction |
   |---|---|
   | `[T, N, C, H, W]` (multi-step Conv2d) | `x.sum(0).mean([0,2,3]) / T → [C]` |
   | `[N, C, H, W]` (single-step Conv2d) | `x.mean([0,2,3]) → [C]` |
   | `[T, N, F]` (multi-step Linear) | `x.sum(0).mean(0) / T → [F]` |
   | `[N, F]` (single-step Linear) | `x.mean(0) → [F]` |

**Hook captures 6 spiking neurons** during forward, but they map differently to the two filter banks:

| Hook name | Shape | Role in CNN_FLANC | Mapped to filter_bank? | Action |
|-----------|-------|-------------------|------------------------|--------|
| `sn1` | `[T,N,1,28,28]` | After `head` (plain Conv2d) | — (no filter_bank yet) | ❌ Dropped |
| `conv1.conv.1` | `[T,N,64,28,28]` | IFNode inside `conv1` DecomBlock | → `filter_bank_1` | ✅ Mapped |
| `sn2` | `[T,N,128,28,28]` | After conv1's 1×1 proj; same ch as filter_bank_2 | — (same channels as filter_bank_2, no FLANC here) | ❌ Dropped |
| `conv2.conv.1` | `[T,N,128,14,14]` | IFNode inside `conv2` DecomBlock | → `filter_bank_2` | ✅ Mapped |
| `sn3` | `[T,N,128,14,14]` | After conv2's 1×1 proj | — (pooled features) | ❌ Dropped |
| `sn4` | `[T,N,10]` | After classifier Linear | Not used by current filter-bank adapter | Dropped |

**Why `sn2` and `sn3` are intentionally dropped**: They are IFNodes applied **after** the 1×1 projection conv inside each DecomBlock — their channel counts (128) equal the filter_bank output dimension, not the low-rank filter_bank input dimension. The spiking representation at those points is already fully determined by `filter_bank_1` → `conv1.conv.1` (for sn2) and `filter_bank_2` → `conv2.conv.1` (for sn3). Hooking them would not add new gradient-masking targets for the FLANCFILTERBankAdapter, since the adapter operates exclusively on `filter_bank_1` / `filter_bank_2`.

The channel alignment for `sn2/sn3` follows the same group-pooling rule: if the hook sees `n_channels` that are a multiple of the target filter_bank's `n_filters`, they are pooled via `fr.view(group_size, n_filters).sum(0)`. If not divisible, a `ValueError` is raised.

The full saliency pipeline:

```
conv1: head → sn1 → conv_basis(filter_bank_1) → conv1.conv.1(IFNode) → 1×1 conv → sn2 → pool1
conv2: pool1 → conv_basis(filter_bank_2) → conv2.conv.1(IFNode) → 1×1 conv → sn3 → pool2
classifier: pool2 → Linear → sn4 → output
```

The FLANCFILTERBankAdapter injects at `filter_bank_1` / `filter_bank_2` level, which is the **upstream bottleneck** — suppressing D_f knowledge at the source rather than at downstream intermediate neurons.

**Current adapter targets**: only FLANC filter-bank parameters are used for
adapter injection. For Fashion-MNIST this means `filter_bank_1` and
`filter_bank_2`; for CIFAR-10/100 this means ResNet block names such as
`layer3.1.filter_bank_2`. The classifier saliency may be observable in hooks,
but the implemented `FLANCFILTERBankAdapter` does not mount a classifier
adapter.

---

### Stage 2 — Sparse Adapter Injection (`sparse_adapter.py`)

**FLANCFILTERBankAdapter** is the core component. It implements a **dynamic forward-pre hook**:

```
During model forward (every batch, every forward pass):
    1. Retrieve original filter_bank from _backup_fb (stored at init)
    2. Compute patched = _backup_fb + (Af * _S * scale)
    3. Inject patched into:
         - model.{fb_name}       (main model reference)
         - model.conv_basis.weight  (convolutional module reference)
```

Key properties:
- `Af` is an `nn.Parameter(torch.zeros_like(original_fb))` — initialized to zero
- `_S` is a registered buffer — shape-aligned to filter_bank via `view(-1,1,1,1)` broadcast
- Gradient hook: `Af.register_hook(lambda g: g * _S)` — zero gradient at S=0 positions
- `apply_patch()`: sets `patch_active=True`; forward uses `_backup_fb + Af * S * scale`
- `remove_patch()`: sets `patch_active=False`; forward uses `_backup_fb`
- The forward pre-hook remains registered once the adapter is injected

---

### Stage 3 — Dual-Objective Temporal Training (`temporal_trainer.py`)

**TemporalUnlearningTrainer** trains only A^f on D_r + D_f simultaneously:

**D_r: Defense — TET Loss**
```python
outputs_r = model(img_r)
loss_retain = TETLoss(outputs_r, label_r)  # (1/T) * Σ_t CE(output[t], label)
```

**D_f: Offense — Direct Probability Suppression**
```python
probs_f = F.softmax(outputs_f.mean(0), dim=1)
target_probs = probs_f.gather(1, label_f.unsqueeze(1))
loss_forget = torch.mean(target_probs)  # minimize → push target class prob → 0
total_loss = loss_retain + alpha * loss_forget
```

**ATan surrogate gradient**: replaces SpikingJelly's default Sigmoid(α=4.0)
  - α=1.0 for early-phase unlearning (gentler gradient)
  - α=2.0 for late-phase unlearning (steeper gradient)

**Soft reset**: all LIF/IF neurons set `v_reset = None` — preserves temporal residual

**Backbone isolation**: `model.eval()` + optimizer only touches `Af` params

---

### Stage 4 — Inference Engine (`inference_engine.py`)

**UnlearningInferenceEngine** manages patch lifecycle:

| Method | Effect |
|--------|--------|
| `apply_patch()` | Sets patch active; forward uses `_backup_fb + Af * S * scale` |
| `remove_patch()` | Sets patch inactive; forward uses `_backup_fb` |
| `toggle_patch()` | Switches between unlearned and normal |
| `export_patch(path)` | Saves A^f, S, backup to `.pt` file |
| `import_patch(path)` | Loads A^f and S from `.pt` file and activates the patch |

The engine is registered into `SFedHIFIUnlearningAgent.inference_engines[model_id]`,
where `model_id` is the model's scale index (0–3 for 25%–100%), **not the client ID**.

---

### Orchestrator (`agent_unlearning.py`)

**SFedHIFIUnlearningAgent** sequences all 4 stages and exposes `full_unlearn()`:

```python
ul_agent = SFedHIFIUnlearningAgent(base_agent, args)
ul_agent.full_unlearn(forget_loader, retain_loader)

# Access inference engine:
model_id = ul_agent._patch_model_id           # e.g. 3 (100% scale)
engine = ul_agent.inference_engines[model_id]  # NOT ul_agent.engines[client_id]
```

---

## Configuration Reference

### Unlearning Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--unlearn` | flag | Enable unlearning mode |
| `--resume` | `''` | FL checkpoint epoch to resume (use `latest` for last epoch) |
| `--forget_class` | -1 | Legacy single-class fallback |
| `--forget_classes` | `''` | Preferred class request interface, e.g. `6`, `6,8`, `6,8,9` |
| `--delete_protocol` | `single` | `single`, `multi_union`, `sequential_training`, `patch_composition`, or `both` |
| `--adapter_placement` | `filterbank_core` | `filterbank_core`, `shallow_fb`, `deep_fb` plus aliases `original`, `shallow`, `deep` |
| `--composition_rule` | `sum` | Patch composition rule: `sum`, `mean`, or `scaled_sum` |
| `--composition_scale` | 1.0 | Scale multiplier for `scaled_sum` |
| `--sequential_forget_scope` | `all_seen` | Sequential training scope: forget all seen requests or current request only |
| `--multi_retain_scope` | `union` | Retain-data scope for multi-class experiments |
| `--unlearn_rounds` | 10 | Number of federated unlearning rounds |
| `--unlearn_epochs` | 10 | Number of BPTT epochs per client |
| `--unlearn_lr` | 1e-3 | Adapter learning rate |
| `--unlearn_wd` | 1e-4 | Adapter weight decay |
| `--unlearn_alpha` | 3.0 | Attack intensity for loss_forget (balance between D_r and D_f) |
| `--eta` | 0.99 | Fire-rate mass fraction (top η% channels selected) |
| `--topk_layer` | 4 | Saliency helper option retained for compatibility |
| `--eval_unlearned` | flag | Evaluate unlearned model (patch active) |
| `--eval_mia` | flag | Run MIA/ReA helpers on compatible single-class paths |
| `--save_patch` | `''` | Save results to this path |

### FL Arguments (relevant to unlearning)

| Argument | Default | Description |
|----------|---------|-------------|
| `--fraction_list` | `''` | Model scales, e.g. `0.25,0.5,0.75,1` |
| `--T` | 10 | SNN simulation time steps |
| `--basis_fraction` | 0.5 | Fraction of channels in each Tucker factor |
| `--n_basis` | 1.0 | Number of basis relative to original channels |
| `--ckpt_dir` | `''` | Explicit FL checkpoint directory to load original backbone weights from |
| `--save` | `test` | Experiment output name; measurement files are written under `checkpoint.dir` |
| `--seed` | 1 | Random seed |
| `--cpu` | flag | Use CPU instead of CUDA |

---

## Weight Saving \& Checkpoints

### FL Backbone Models

Saved by `checkpoint` in `utility.py` → directory `./experiment/{save}/model/`:

```
./experiment/{save}/model/model_m{model_id}_{epoch}.pt
./experiment/{save}/model/model_m{model_id}_best.pt
./experiment/{save}/model/model_m{model_id}_latest.pt
```

Each client (model scale) gets one file. `model_id` maps from `--fraction_list`:
- 0 → 25%, 1 → 50%, 2 → 75%, 3 → 100% (default ordering)

### FL Checkpoint Loading

Unlearning entry points load all FL agent models from `--resume` before
triggering unlearning:

```python
for agent in agent_list:
    agent.load_all(ckpt_model_dir, load='checkpoint', resume=args.resume, ...)
```

When `--ckpt_dir` is passed, it overrides the default experiment path. Example:

```bash
--ckpt_dir ./experiment/fedavg_cifar10_iid --resume latest
```

loads:

```text
./experiment/fedavg_cifar10_iid/model/model_m0_latest.pt
./experiment/fedavg_cifar10_iid/model/model_m1_latest.pt
./experiment/fedavg_cifar10_iid/model/model_m2_latest.pt
./experiment/fedavg_cifar10_iid/model/model_m3_latest.pt
```

The unlearning code then operates on the loaded model in memory, modifies only
the adapter patch, and does **not** overwrite the original backbone checkpoint
files.

### Runtime Adapter Weights

Adapter weights are created at runtime:

```python
Af = nn.Parameter(torch.zeros_like(original_filter_bank))
patched = backup_filter_bank + Af * saliency_mask * scale
```

For Fashion-MNIST (`spiking_cnn_flanc`), the adapter reads original filter-bank
weights from:

```text
filter_bank_1
filter_bank_2
```

For CIFAR-10/CIFAR-100 (`spiking_resnet_flanc`), it reads:

```text
layer1.0.filter_bank_1   layer1.0.filter_bank_2
layer1.1.filter_bank_1   layer1.1.filter_bank_2
layer2.0.filter_bank_1   layer2.0.filter_bank_2
layer2.1.filter_bank_1   layer2.1.filter_bank_2
layer3.0.filter_bank_1   layer3.0.filter_bank_2
layer3.1.filter_bank_1   layer3.1.filter_bank_2
layer4.0.filter_bank_1   layer4.0.filter_bank_2
layer4.1.filter_bank_1   layer4.1.filter_bank_2
```

Only `Af` is uploaded/downloaded during adapter FedAvg. Full model weights are
not communicated during unlearning.

---

## Logging

SwanLab is initialized in `trainer_FL.py` for FL training:

```python
from swanlab import init
self.run = swanlab.init(mode="local", project=args.project)
self.run.name = args.save
```

For unlearning, metrics are printed to stdout/nohup logs and written to result
files under `checkpoint.dir`. Depending on the entry point and protocol, look
for:

```text
unlearning_comm_comp.txt
unlearning_comm_comp_cifar10.txt
unlearning_comm_comp_cifar100.txt
unlearning_resource_protocol.txt
unlearning_resource_protocol_cifar10.txt
unlearning_resource_protocol_cifar100.txt
```

The experiment log file is still at `./experiment/{save}/log.txt` when using
the default checkpoint directory layout.

To view logs locally:
```bash
swanlab watch ./experiment/{save}/swanlog
```

---

## Acknowledgements

This project builds upon:

- [SpikingJelly](https://github.com/fangwei123456/spikingjelly) — spiking neural network framework
- [FLANC](https://github.com/HarukiYqM/All-In-One-Neural-Composition) — filter bank neural composition

We thank the authors for making their code publicly available.

---

## Citation

```bibtex
@article{sfedhifi2026,
  title={SFedHIFI: Fire Rate-Based Heterogeneous Information Fusion for Spiking Federated Learning},
  author={},
  booktitle={AAAI},
  year={2026}
}
```
