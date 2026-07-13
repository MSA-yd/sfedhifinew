#!/usr/bin/env python3
"""
Plot ablation results from collect_ablation_results.py CSV output.

Generates:
  - alpha curve: FA/RA vs unlearn_alpha
  - eta Pareto: FA/RA vs active_param_ratio, colored by eta
  - protocol bar chart: FA/RA by delete_protocol
  - ReA curves: per-experiment relearning curves
  - resource bars: Comm / Comp / GPU memory

Usage:
    python scripts/plot_ablation.py --csv results/ablation_all.csv --out figs/ablation
    python scripts/plot_ablation.py --csv results/ablation_alpha.csv --out figs/alpha --filter-type alpha
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def _to_float(series):
    return pd.to_numeric(series, errors='coerce')


def _parse_rea_scores(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        scores = ast.literal_eval(text)
        if isinstance(scores, list) and scores:
            return [float(x) for x in scores]
    except (SyntaxError, ValueError):
        return None
    return None


def plot_alpha_curve(df: pd.DataFrame, out_dir: Path):
    sub = df.dropna(subset=['unlearn_alpha']).copy()
    if sub.empty:
        return
    sub['unlearn_alpha'] = _to_float(sub['unlearn_alpha'])
    sub = sub.sort_values('unlearn_alpha')
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sub['unlearn_alpha'], _to_float(sub['FA_Union']), 'o-', label='FA')
    ax.plot(sub['unlearn_alpha'], _to_float(sub['RA']), 's-', label='RA')
    ax.set_xlabel('unlearn_alpha')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Unlearn Alpha Ablation')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / 'alpha_fa_ra_curve.png', dpi=200)
    plt.close(fig)


def plot_eta_pareto(df: pd.DataFrame, out_dir: Path):
    sub = df.dropna(subset=['eta']).copy()
    if sub.empty:
        return
    sub['eta'] = _to_float(sub['eta'])
    sub = sub.sort_values('eta')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    x = _to_float(sub['Active_param_ratio'])
    fa = _to_float(sub['FA_Union'])
    ra = _to_float(sub['RA'])
    etas = sub['eta'].astype(str).tolist()

    axes[0].scatter(x, fa, s=80)
    for xi, yi, label in zip(x, fa, etas):
        axes[0].annotate(f'η={label}', (xi, yi), textcoords='offset points', xytext=(4, 4), fontsize=8)
    axes[0].set_xlabel('Active param ratio (%)')
    axes[0].set_ylabel('FA (%)')
    axes[0].set_title('Eta vs Forget Accuracy')
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(x, ra, s=80, color='tab:orange')
    for xi, yi, label in zip(x, ra, etas):
        axes[1].annotate(f'η={label}', (xi, yi), textcoords='offset points', xytext=(4, 4), fontsize=8)
    axes[1].set_xlabel('Active param ratio (%)')
    axes[1].set_ylabel('RA (%)')
    axes[1].set_title('Eta vs Retain Accuracy')
    axes[1].grid(True, alpha=0.3)

    fig.suptitle('Saliency Eta Pareto (sparsity vs quality)')
    fig.tight_layout()
    fig.savefig(out_dir / 'eta_pareto.png', dpi=200)
    plt.close(fig)


def plot_placement_bars(df: pd.DataFrame, out_dir: Path):
    sub = df.dropna(subset=['adapter_placement']).copy()
    if sub.empty:
        return
    order = ['shallow_fb', 'deep_fb', 'filterbank_core']
    present = [p for p in order if p in sub['adapter_placement'].values]
    extra = [p for p in sub['adapter_placement'].unique() if p not in present]
    placement_order = present + sorted(extra)
    grouped = sub.groupby('adapter_placement', as_index=False).agg({
        'FA_Union': 'mean',
        'RA': 'mean',
        'Global_Acc': 'mean',
    })
    grouped['adapter_placement'] = pd.Categorical(
        grouped['adapter_placement'], categories=placement_order, ordered=True
    )
    grouped = grouped.sort_values('adapter_placement')
    x = range(len(grouped))
    width = 0.25
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i - width for i in x], _to_float(grouped['FA_Union']), width, label='FA')
    ax.bar(x, _to_float(grouped['RA']), width, label='RA')
    ax.bar([i + width for i in x], _to_float(grouped['Global_Acc']), width, label='Global')
    ax.set_xticks(list(x))
    ax.set_xticklabels(grouped['adapter_placement'], rotation=15)
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Adapter Placement Comparison')
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / 'placement_comparison.png', dpi=200)
    plt.close(fig)


def plot_protocol_bars(df: pd.DataFrame, out_dir: Path):
    sub = df.dropna(subset=['delete_protocol']).copy()
    if sub.empty:
        return
    grouped = sub.groupby('delete_protocol', as_index=False).agg({
        'FA_Union': 'mean',
        'RA': 'mean',
        'Global_Acc': 'mean',
    })
    x = range(len(grouped))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([i - width for i in x], _to_float(grouped['FA_Union']), width, label='FA')
    ax.bar(x, _to_float(grouped['RA']), width, label='RA')
    ax.bar([i + width for i in x], _to_float(grouped['Global_Acc']), width, label='Global')
    ax.set_xticks(list(x))
    ax.set_xticklabels(grouped['delete_protocol'], rotation=15)
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Delete Protocol Comparison')
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / 'protocol_comparison.png', dpi=200)
    plt.close(fig)


def plot_rea_curves(df: pd.DataFrame, out_dir: Path, max_curves: int = 8):
    curves = []
    for _, row in df.iterrows():
        scores = _parse_rea_scores(row.get('ReA_Scores'))
        if scores:
            curves.append((row.get('experiment_name', 'exp'), scores))
    if not curves:
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, scores in curves[:max_curves]:
        epochs = list(range(1, len(scores) + 1))
        ax.plot(epochs, scores, marker='o', label=str(name)[:40])
    ax.set_xlabel('ReA epoch')
    ax.set_ylabel('Forget-class accuracy (%)')
    ax.set_title('Relearning Attack Curves')
    ax.legend(fontsize=7, loc='best')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / 'rea_curves.png', dpi=200)
    plt.close(fig)


def plot_resource_bars(df: pd.DataFrame, out_dir: Path):
    sub = df.copy()
    if sub.empty:
        return
    metrics = [
        ('Comm_per_round_MB', 'Comm/round (MB)'),
        ('Total_Comp_s', 'Total Comp (s)'),
        ('Pre_Eval_GPU_memory_peak_MB', 'Pre-eval GPU peak (MB)'),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    labels = sub['experiment_name'].astype(str).str.slice(0, 20).tolist()
    x = range(len(sub))

    for ax, (col, title) in zip(axes, metrics):
        vals = _to_float(sub[col])
        ax.bar(x, vals)
        ax.set_title(title)
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=60, ha='right', fontsize=7)
        ax.grid(True, axis='y', alpha=0.3)

    fig.suptitle('Resource Footprint')
    fig.tight_layout()
    fig.savefig(out_dir / 'resource_footprint.png', dpi=200)
    plt.close(fig)


def plot_noiid_comparison(df: pd.DataFrame, out_dir: Path):
    sub = df[df['split'] == 'noiid'].dropna(subset=['dirichlet_alpha']).copy()
    if sub.empty:
        return
    sub['dirichlet_alpha'] = _to_float(sub['dirichlet_alpha'])
    sub = sub.sort_values('dirichlet_alpha')
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sub['dirichlet_alpha'], _to_float(sub['FA_Union']), 'o-', label='FA')
    ax.plot(sub['dirichlet_alpha'], _to_float(sub['RA']), 's-', label='RA')
    ax.set_xlabel('Dirichlet alpha')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Non-IID Robustness')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / 'noiid_robustness.png', dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Plot ablation CSV results')
    parser.add_argument('--csv', type=str, default='results/ablation_all.csv')
    parser.add_argument('--out', type=str, default='figs/ablation')
    parser.add_argument('--filter-type', type=str, default='all',
                        choices=['all', 'alpha', 'eta', 'placement', 'protocol', 'noiid', 'rea'])
    parser.add_argument('--dataset', type=str, default='',
                        choices=['', 'cifar10', 'cifar100', 'fashion'],
                        help='Optional filter rows by dataset column')
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.is_file():
        raise SystemExit(f"CSV not found: {csv_path}. Run collect_ablation_results.py first.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)
    if args.dataset:
        if 'dataset' not in df.columns:
            raise SystemExit("CSV has no 'dataset' column; re-run collect_ablation_results.py")
        df = df[df['dataset'] == args.dataset].copy()
        if df.empty:
            raise SystemExit(f"No rows for dataset={args.dataset}")

    if args.filter_type in ('all', 'alpha'):
        plot_alpha_curve(df, out_dir)
    if args.filter_type in ('all', 'eta'):
        plot_eta_pareto(df, out_dir)
    if args.filter_type in ('all', 'placement'):
        plot_placement_bars(df, out_dir)
    if args.filter_type in ('all', 'protocol'):
        plot_protocol_bars(df, out_dir)
    if args.filter_type in ('all', 'rea'):
        plot_rea_curves(df, out_dir)
    if args.filter_type in ('all', 'noiid'):
        plot_noiid_comparison(df, out_dir)
    if args.filter_type == 'all':
        plot_resource_bars(df, out_dir)

    print(f"Figures saved to {out_dir}/")


if __name__ == '__main__':
    main()
