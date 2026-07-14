# Strong-Submission Experiment Guide

This project studies federated SNN class unlearning. Do not rerun FL
pretraining or retain-set retraining for the unlearning suite; every method
starts from the same pretrained FL checkpoint and fixed client partition.

## Checkpoints

Expected checkpoint layout:

```text
experiment/fedavg_cifar10_iid/model/model_m0_latest.pt
experiment/fedavg_cifar10_iid/model/model_m1_latest.pt
experiment/fedavg_cifar10_iid/model/model_m2_latest.pt
experiment/fedavg_cifar10_iid/model/model_m3_latest.pt
```

The scale mapping is:

```text
m0 -> 0.25
m1 -> 0.5
m2 -> 0.75
m3 -> 1.0
```

Use `--ckpt_dir` only for loading. Use `--run_dir` for new outputs so old
checkpoint directories and previous results are not overwritten.

## Single Experiment

```bash
python main_unlearning_measure_cifar10.py \
  --dir_data ./data \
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
  --resume latest \
  --ckpt_dir ./experiment/fedavg_cifar10_iid \
  --run_dir results/cifar10/iid/spikebypass/single/scale_1.0/seed_1 \
  --unlearn \
  --forget_classes 6 \
  --method spikebypass \
  --mask_strategy local \
  --aggregation vanilla \
  --objective combined \
  --unlearn_rounds 10 \
  --unlearn_epochs 1 \
  --unlearn_lr 0.0001 \
  --unlearn_alpha 0.05 \
  --eta 0.99 \
  --adapter_placement filterbank_core \
  --seed 1 \
  --unlearning_seed 1
```

## Four GPU P0 Suite

```bash
python scripts/run_strong_submission_suite.py \
  --priority p0 \
  --gpus 0,1,2,3 \
  --seeds 1,2,3 \
  --resume \
  --skip-existing
```

Dry run:

```bash
python scripts/run_strong_submission_suite.py --priority p0 --dry-run
```

Smoke command generation:

```bash
python scripts/run_strong_submission_suite.py --smoke --dry-run
```

## Summaries

```bash
python scripts/summarize_results.py \
  --results-root results \
  --output-dir results/summary
```

The summarizer keeps seed-level values (`seed_1`, `seed_2`, `seed_3`) and also
writes mean/std columns. It does not choose the best seed.

## Figures

```bash
python scripts/make_paper_figures.py \
  --summary-dir results/summary \
  --output-dir figures
```

Figures are rendered with matplotlib/Agg to PDF, SVG, and 300-dpi PNG. Data
figures read summary CSV files. Missing source CSV data causes the corresponding
figure to be skipped instead of filled with hand-written values.

## Communication Audit

Use `utils/communication_accounting.py` for tensor-derived byte accounting.
It reports both MB (`10^6`) and MiB (`2^20`), and separates adapter and mask
payloads.

## CRIA vs True MIA

`unlearning/cria_evaluator.py` implements Class-Residual Inference Attack:
forget-class outputs vs retain-class outputs using temporally averaged logits.
It is not standard membership inference.

`unlearning/true_mia_evaluator.py` implements sample-level MIA for member vs
held-out non-member samples from the same forget class.

## Relearning Attack

`unlearning/relearning_attack.py` records epochs `[0, 1, 2, 5, 10, 20]` and
supports the LR grid `[0.001, 0.005, 0.01, 0.05, 0.1]`.

## Common Issues

- Missing checkpoint: verify `model_m{0..3}_latest.pt` under `--ckpt_dir/model`.
- Non-IID checkpoint missing: train or copy the matching fixed-partition
  checkpoint before running non-IID unlearning.
- CUDA OOM: reduce `--batch_size`; keep `--unlearn_rounds` and seed protocol.
- Resume interrupted suite: rerun the scheduler with `--skip-existing`.
- Rerun failed tasks only: add `--rerun-failed`.
