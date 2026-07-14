"""Summarize unified strong-submission result directories into CSV tables."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Iterable


SUMMARY_FILES = [
    "main_results.csv",
    "baseline_comparison.csv",
    "loss_ablation.csv",
    "alpha_ablation.csv",
    "eta_ablation.csv",
    "placement_ablation.csv",
    "aggregation_ablation.csv",
    "scale_results.csv",
    "iid_noniid_results.csv",
    "multiclass_results.csv",
    "cria_results.csv",
    "mia_results.csv",
    "relearning_curves.csv",
    "communication_audit.csv",
    "layerwise_statistics.csv",
    "mask_overlap.csv",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--output-dir", default="results/summary")
    return parser.parse_args()


def load_runs(root: Path) -> list[dict]:
    rows: list[dict] = []
    for metrics_path in root.rglob("metrics.json"):
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        parts = metrics_path.relative_to(root).parts
        if len(parts) >= 6:
            metrics.setdefault("dataset", parts[0])
            metrics.setdefault("partition", parts[1])
            metrics.setdefault("method", parts[2])
            metrics.setdefault("protocol", parts[3])
            metrics.setdefault("scale", parts[4].replace("scale_", ""))
            metrics.setdefault("seed", parts[5].replace("seed_", ""))
        rows.append(metrics)
    return rows


def numeric(row: dict, key: str):
    try:
        return float(row[key])
    except Exception:
        return None


def summarize(rows: Iterable[dict], group_keys: list[str], metric_keys: list[str]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = tuple(str(row.get(k, "")) for k in group_keys)
        groups.setdefault(key, []).append(row)
    out = []
    for key, group in sorted(groups.items()):
        record = {k: v for k, v in zip(group_keys, key)}
        for metric in metric_keys:
            vals = [numeric(row, metric) for row in group]
            vals = [v for v in vals if v is not None]
            if vals:
                record[f"{metric}_mean"] = statistics.mean(vals)
                record[f"{metric}_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
                record[f"{metric}_mean_std"] = f"{record[f'{metric}_mean']:.4f} +/- {record[f'{metric}_std']:.4f}"
            for seed in [1, 2, 3]:
                seed_vals = [
                    numeric(row, metric)
                    for row in group
                    if str(row.get("seed")) == str(seed)
                ]
                if seed_vals and seed_vals[0] is not None:
                    record[f"{metric}_seed_{seed}"] = seed_vals[0]
        out.append(record)
    return out


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys or ["dataset", "partition", "method", "protocol", "scale", "seed"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> int:
    args = parse_args()
    root = Path(args.results_root)
    output_dir = Path(args.output_dir)
    rows = load_runs(root)
    metrics = ["FA", "RA", "Global_Test_Acc", "Comm_Ulearn_MB", "Comp_Ulearn_s"]
    main = summarize(rows, ["dataset", "partition", "method", "protocol", "scale"], metrics)
    write_csv(output_dir / "main_results.csv", main)

    write_csv(output_dir / "baseline_comparison.csv", [r for r in main if r.get("method") in {
        "spikebypass", "full_model_ft", "dense_fb_adapter", "random_mask_adapter", "naive_channel_saliency"
    }])
    write_csv(output_dir / "loss_ablation.csv", summarize(rows, ["dataset", "partition", "objective"], metrics))
    write_csv(output_dir / "alpha_ablation.csv", summarize(rows, ["dataset", "partition", "method", "alpha"], metrics))
    write_csv(output_dir / "eta_ablation.csv", summarize(rows, ["dataset", "partition", "method", "eta"], metrics))
    write_csv(output_dir / "placement_ablation.csv", summarize(rows, ["dataset", "partition", "method", "placement"], metrics))
    write_csv(output_dir / "aggregation_ablation.csv", summarize(rows, ["dataset", "partition", "aggregation"], metrics))
    write_csv(output_dir / "scale_results.csv", summarize(rows, ["dataset", "partition", "method", "scale"], metrics))
    write_csv(output_dir / "iid_noniid_results.csv", summarize(rows, ["dataset", "partition", "method"], metrics))
    write_csv(
        output_dir / "multiclass_results.csv",
        summarize(
            [r for r in rows if "," in str(r.get("forget_classes", ""))],
            ["dataset", "partition", "protocol", "forget_classes"],
            metrics,
        ),
    )

    # Placeholders with headers preserve the expected artifact contract without fabricating data.
    for name in SUMMARY_FILES:
        path = output_dir / name
        if not path.exists():
            write_csv(path, [])
    print(f"Loaded {len(rows)} runs; summaries written to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
