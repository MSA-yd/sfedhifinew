"""Generate paper figures from summary CSV files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-dir", default="results/summary")
    parser.add_argument("--output-dir", default="figures")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save_all(fig, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None, bbox_inches="tight")
    _plt().close(fig)


def fig1_method(output_dir: Path) -> None:
    plt = _plt()
    from matplotlib.patches import FancyArrowPatch, Rectangle

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.axis("off")
    boxes = [
        ("Filter-bank decomposition\nG groups x K bases\n1x1 projection", 0.04, 0.55),
        ("Basis-aligned saliency\nchannels -> (g,b)\nsum over groups\neta mask", 0.29, 0.55),
        ("Consensus mask + adapter\nweighted client saliency\nB + A*S", 0.54, 0.55),
        ("Federated training\nfrozen backbone\nmasked gradients\npatch on/off", 0.79, 0.55),
    ]
    for idx, (text, x, y) in enumerate(boxes):
        rect = Rectangle((x, y - 0.22), 0.19, 0.32, facecolor="#F7F7F7", edgecolor=PALETTE[idx], linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + 0.095, y - 0.06, text, ha="center", va="center", fontsize=9)
        if idx < len(boxes) - 1:
            ax.add_patch(FancyArrowPatch((x + 0.19, y - 0.06), (x + 0.25, y - 0.06), arrowstyle="->", mutation_scale=12))
    ax.text(0.5, 0.9, "SpikeBypass: Basis-Aligned Sparse Filter-Bank Patching", ha="center", fontsize=13)
    save_all(fig, output_dir / "main" / "fig1_method")


def fig2_pareto(summary_dir: Path, output_dir: Path) -> None:
    rows = read_csv(summary_dir / "baseline_comparison.csv")
    rows = [r for r in rows if r.get("FA_mean") and r.get("RA_mean")]
    if not rows:
        return
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for idx, row in enumerate(rows):
        x = float(row["FA_mean"])
        y = float(row["RA_mean"])
        comm = float(row.get("Comm_Ulearn_MB_mean") or 1.0)
        ax.scatter(x, y, s=max(40, comm), color=PALETTE[idx % len(PALETTE)], label=row.get("method", "method"), alpha=0.85)
    ax.set_xlabel("FA (lower is better)")
    ax.set_ylabel("RA (higher is better)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)
    save_all(fig, output_dir / "main" / "fig2_fa_ra_pareto")


def fig5_scale(summary_dir: Path, output_dir: Path) -> None:
    rows = read_csv(summary_dir / "scale_results.csv")
    rows = [r for r in rows if r.get("scale") and r.get("FA_mean") and r.get("RA_mean")]
    if not rows:
        return
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for metric, color in [("FA_mean", PALETTE[1]), ("RA_mean", PALETTE[0])]:
        ordered = sorted(rows, key=lambda r: float(r["scale"]))
        ax.plot([float(r["scale"]) for r in ordered], [float(r[metric]) for r in ordered], marker="o", color=color, label=metric.replace("_mean", ""))
    ax.set_xlabel("Model scale")
    ax.set_ylabel("Accuracy (%)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    save_all(fig, output_dir / "main" / "fig5_scale_robustness")


def generic_empty_safe_figures(summary_dir: Path, output_dir: Path) -> None:
    mapping = {
        "relearning_curves.csv": output_dir / "main" / "fig7_relearning",
        "cria_results.csv": output_dir / "appendix" / "fig_cria_roc",
        "mia_results.csv": output_dir / "appendix" / "fig_true_mia_roc",
        "communication_audit.csv": output_dir / "appendix" / "fig_efficiency_pareto",
        "mask_overlap.csv": output_dir / "appendix" / "fig_mask_jaccard_iid",
        "layerwise_statistics.csv": output_dir / "main" / "fig4_layerwise_patch",
        "multiclass_results.csv": output_dir / "main" / "fig6_multiclass_protocols",
    }
    for csv_name, stem in mapping.items():
        rows = read_csv(summary_dir / csv_name)
        if not rows:
            continue
        plt = _plt()
        fig, ax = plt.subplots(figsize=(5, 3.6))
        numeric_cols = [k for k in rows[0].keys() if k and k not in {"dataset", "partition", "method", "protocol"}]
        if numeric_cols:
            values = []
            labels = []
            for row in rows[:8]:
                for col in numeric_cols[:1]:
                    try:
                        values.append(float(row[col]))
                        labels.append(row.get("method") or row.get("protocol") or col)
                    except Exception:
                        pass
            if values:
                ax.bar(range(len(values)), values, color=PALETTE[0])
                ax.set_xticks(range(len(labels)))
                ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.grid(True, axis="y", alpha=0.25)
        save_all(fig, stem)


def main() -> int:
    args = parse_args()
    summary_dir = Path(args.summary_dir)
    output_dir = Path(args.output_dir)
    fig1_method(output_dir)
    fig2_pareto(summary_dir, output_dir)
    fig5_scale(summary_dir, output_dir)
    generic_empty_safe_figures(summary_dir, output_dir)
    print(f"Figures written under {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
