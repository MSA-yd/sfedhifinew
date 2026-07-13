#!/usr/bin/env python3
"""
Collect ablation metrics from log files and result txt into a unified CSV.

Supports CIFAR-10, CIFAR-100, and Fashion-MNIST log prefixes.

Usage:
    python scripts/collect_ablation_results.py
    python scripts/collect_ablation_results.py --logs logs --output results/ablation_all.csv
    python scripts/collect_ablation_results.py --dataset cifar10 --output results/ablation_cifar10.csv
"""

from __future__ import annotations

import argparse
import ast
import csv
import re
from pathlib import Path


CSV_FIELDS = [
    'experiment_name',
    'log_file',
    'dataset',
    'split',
    'dirichlet_alpha',
    'forget_classes',
    'delete_protocol',
    'adapter_placement',
    'unlearn_rounds',
    'unlearn_epochs',
    'unlearn_alpha',
    'eta',
    'FA_Union',
    'FA_class_6',
    'FA_class_8',
    'FA_class_9',
    'RA',
    'Global_Acc',
    'MIA_Acc_single',
    'ReA_Last_single',
    'ReA_Scores',
    'ReA_AUC_norm',
    'Adapter_params_dense',
    'Adapter_params_active',
    'Trainable_param_ratio',
    'Active_param_ratio',
    'Adapter_sparsity',
    'Comm_per_round_MB',
    'Total_Comm_MB',
    'Wall_clock_per_round_avg_s',
    'Total_Comp_s',
    'Pre_Eval_GPU_memory_peak_MB',
    'GPU_memory_peak_MB',
]


def _safe_float(value):
    if value is None or value == '':
        return ''
    try:
        return float(value)
    except (TypeError, ValueError):
        return ''


def _parse_namespace_line(text: str) -> dict:
    match = re.search(r"Namespace\((.+)\)\s*$", text, re.MULTILINE)
    if not match:
        return {}
    blob = match.group(1)
    out = {}
    for key in (
        'split', 'alpha', 'forget_classes', 'delete_protocol',
        'adapter_placement', 'unlearn_rounds', 'unlearn_epochs',
        'unlearn_alpha', 'eta',
    ):
        m = re.search(rf"{key}='?([^',)]+)'?", blob)
        if m:
            out[key] = m.group(1).strip("'")
    return out


def _parse_key_values(text: str) -> dict:
    out = {}
    patterns = {
        'FA_Union': r'FA-Union\s*:\s*([\d.]+)%',
        'RA': r'RA \(Retain Accuracy\)\s*:\s*([\d.]+)%',
        'Global_Acc': r'Global Test Accuracy\s*:\s*([\d.]+)%',
        'Pre_Eval_GPU_memory_peak_MB': r'Pre-eval GPU peak\s*:\s*([\d.]+)\s*MB',
        'MIA_Acc_single': r'MIA Accuracy:\s*([\d.]+)%',
        'ReA_Last_single': r'ReA \(last epoch\):\s*([\d.]+)%',
        'Comm_per_round_MB': r'Comm/round:\s*([\d.]+)\s*MB',
        'Total_Comm_MB': r'Total Comm:\s*([\d.]+)\s*MB',
        'Wall_clock_per_round_avg_s': r'Wall-clock/round avg:\s*([\d.]+)\s*s',
        'Total_Comp_s': r'Total Comp:\s*([\d.]+)\s*s',
        'GPU_memory_peak_MB': r'GPU memory peak:\s*([\d.]+)\s*MB',
        'Adapter_params_dense': r'Adapter params \(dense\):\s*([\d,]+)',
        'Adapter_params_active': r'Adapter params \(active\):\s*([\d,]+)',
        'Trainable_param_ratio': r'Trainable param ratio:\s*([\d.]+)%',
        'Active_param_ratio': r'Active param ratio:\s*([\d.]+)%',
        'Adapter_sparsity': r'Adapter sparsity:\s*([\d.]+)%',
    }
    for key, pattern in patterns.items():
        m = re.search(pattern, text)
        if m:
            val = m.group(1).replace(',', '')
            out[key] = val

    for cls in (6, 8, 9):
        m = re.search(rf'FA_class_{cls}\s*:\s*([\d.]+)%', text)
        if m:
            out[f'FA_class_{cls}'] = m.group(1)

    rea_scores = None
    m = re.search(r'ReA_Scores\s*=\s*(\[[^\]]+\])', text)
    if m:
        try:
            rea_scores = ast.literal_eval(m.group(1))
        except (SyntaxError, ValueError):
            rea_scores = None
    if rea_scores is None:
        scores = []
        for m in re.finditer(r'\[Relearning\] Epoch \d+/\d+ \| ReA:\s*([\d.]+)%', text):
            scores.append(float(m.group(1)))
        if scores:
            rea_scores = scores
    if rea_scores:
        out['ReA_Scores'] = str(rea_scores)
        out['ReA_Last_single'] = out.get('ReA_Last_single') or rea_scores[-1]
        # Normalized AUC: average recovery over epochs (0=best privacy, 1=fully relearned)
        out['ReA_AUC_norm'] = sum(rea_scores) / (100.0 * len(rea_scores))

    return out


def _parse_result_txt(path: Path) -> dict:
    if not path.is_file():
        return {}
    text = path.read_text(encoding='utf-8', errors='ignore')
    out = {}
    kv_map = {
        'FA_Union': 'FA',
        'RA': 'RA',
        'Global_Acc': 'Global_Test_Acc',
        'Total_Comm_MB': 'Comm_Ulearn (MB)',
        'Total_Comp_s': 'Comp_Ulearn (s)',
        'Wall_clock_per_round_avg_s': 'Wall_clock_per_round_avg (s)',
        'Adapter_params_dense': 'Adapter_params_dense',
        'Adapter_params_active': 'Adapter_params_active',
        'Trainable_param_ratio': 'Trainable_param_ratio',
        'Active_param_ratio': 'Active_param_ratio',
        'Adapter_sparsity': 'Adapter_sparsity',
        'GPU_memory_peak_MB': 'GPU_memory_peak_mb',
        'Comm_per_round_MB': 'Adapter_mb_per_round (MB)',
    }
    for dst, src in kv_map.items():
        m = re.search(rf'^{re.escape(src)}\s*=\s*([\d.eE+-]+)', text, re.MULTILINE)
        if m:
            out[dst] = m.group(1)
    m = re.search(r'ReA_Scores\s*=\s*(\[[^\]]+\])', text)
    if m:
        try:
            scores = ast.literal_eval(m.group(1))
            out['ReA_Scores'] = str(scores)
            out['ReA_Last_single'] = scores[-1]
            out['ReA_AUC_norm'] = sum(scores) / (100.0 * len(scores))
        except (SyntaxError, ValueError):
            pass
    return out


DATASET_LOG_PREFIXES = {
    'cifar10': ('cifar10', 'unlearning_comm_comp_cifar10.txt'),
    'cifar100': ('cifar100', 'unlearning_comm_comp_cifar100.txt'),
    'fashion': ('fashion', 'unlearning_comm_comp.txt'),
}


def _infer_dataset(name: str) -> str:
    if name.startswith('cifar100'):
        return 'cifar100'
    if name.startswith('fashion'):
        return 'fashion'
    if 'cifar10' in name or name.startswith('cifar10'):
        return 'cifar10'
    return ''


def _infer_from_filename(name: str) -> dict:
    out = {'dataset': _infer_dataset(name)}
    if 'noiid' in name:
        out['split'] = 'noiid'
        m = re.search(r'noiid_a([\d.]+)', name)
        if m:
            out['dirichlet_alpha'] = m.group(1)
    else:
        out['split'] = 'iid'

    protocols = (
        'sequential_training', 'patch_composition', 'multi_union', 'single'
    )
    for proto in protocols:
        if proto in name:
            out['delete_protocol'] = proto
            break

    for placement in ('filterbank_core', 'shallow_fb', 'deep_fb'):
        if placement in name:
            out['adapter_placement'] = placement
            break

    patterns = [
        r'cifar10(?:_noiid_a[\d.]+)?_([a-z_]+)_([a-z_]+)_([\d,]+)_',
        r'cifar100_([a-z_]+)_([a-z_]+)_([\d,]+)_',
        r'fashion_([a-z_]+)_([a-z_]+)_([\d,]+)_',
    ]
    for pattern in patterns:
        m = re.search(pattern, name)
        if m:
            out.setdefault('delete_protocol', m.group(1))
            out.setdefault('adapter_placement', m.group(2))
            fc = m.group(3)
            if fc.isdigit() and len(fc) > 1 and ',' not in fc:
                fc = ','.join(list(fc))
            out['forget_classes'] = fc
            break
    return out


def parse_log_file(path: Path, experiment_dir: Path | None = None) -> dict:
    text = path.read_text(encoding='utf-8', errors='ignore')
    row = {'log_file': str(path), 'experiment_name': path.stem}
    row.update(_infer_from_filename(path.name))
    row.update(_parse_namespace_line(text))
    row.update(_parse_key_values(text))

    if row.get('split') == 'noiid':
        row['dirichlet_alpha'] = row.get('dirichlet_alpha') or row.get('alpha', '')
    else:
        row['dirichlet_alpha'] = ''

    if experiment_dir is not None:
        dataset = row.get('dataset', '')
        txt_candidates = []
        if dataset and dataset in DATASET_LOG_PREFIXES:
            txt_candidates.append(DATASET_LOG_PREFIXES[dataset][1])
        txt_candidates.extend([
            'unlearning_comm_comp_cifar10.txt',
            'unlearning_comm_comp_cifar100.txt',
            'unlearning_comm_comp.txt',
            'unlearning_resource_protocol_cifar10.txt',
        ])
        for txt_name in txt_candidates:
            txt_path = experiment_dir / txt_name
            if txt_path.is_file():
                merged = _parse_result_txt(txt_path)
                for k, v in merged.items():
                    row.setdefault(k, v)
                break

    # Normalize field names from namespace
    if 'alpha' in row and not row.get('dirichlet_alpha') and row.get('split') == 'noiid':
        row['dirichlet_alpha'] = row['alpha']

    return row


def collect_rows(logs_dir: Path, experiment_dir: Path | None,
                 dataset_filter: str | None = None) -> list[dict]:
    rows = []
    prefixes = []
    if dataset_filter and dataset_filter in DATASET_LOG_PREFIXES:
        prefixes = [DATASET_LOG_PREFIXES[dataset_filter][0]]
    else:
        prefixes = [p[0] for p in DATASET_LOG_PREFIXES.values()]

    for log_path in sorted(logs_dir.glob('*.log')):
        if not any(log_path.name.startswith(p) for p in prefixes):
            continue
        row = parse_log_file(log_path, experiment_dir)
        if dataset_filter and row.get('dataset') != dataset_filter:
            continue
        rows.append(row)
    return rows


def write_csv(rows: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"Wrote {len(rows)} rows to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Collect ablation results into CSV')
    parser.add_argument('--logs', type=str, default='logs', help='Directory of .log files')
    parser.add_argument('--experiment-dir', type=str, default='',
                        help='Optional experiment dir with result txt files')
    parser.add_argument('--output', type=str, default='results/ablation_all.csv')
    parser.add_argument('--dataset', type=str, default='',
                        choices=['', 'cifar10', 'cifar100', 'fashion'],
                        help='Optional filter by dataset prefix')
    args = parser.parse_args()

    logs_dir = Path(args.logs)
    if not logs_dir.is_dir():
        raise SystemExit(f"Logs directory not found: {logs_dir}")

    experiment_dir = Path(args.experiment_dir) if args.experiment_dir else None
    dataset_filter = args.dataset or None
    rows = collect_rows(logs_dir, experiment_dir, dataset_filter)
    write_csv(rows, Path(args.output))


if __name__ == '__main__':
    main()
