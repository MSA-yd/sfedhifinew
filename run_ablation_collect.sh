#!/bin/bash
# Collect ablation logs into CSV and generate figures.
#
# Usage:
#   bash run_ablation_collect.sh
#   bash run_ablation_collect.sh results/ablation_alpha.csv figs/alpha

CSV_OUT=${1:-results/ablation_all.csv}
FIG_OUT=${2:-figs/ablation}

cd "$(dirname "$0")"

python scripts/collect_ablation_results.py --logs logs --output "${CSV_OUT}"
python scripts/plot_ablation.py --csv "${CSV_OUT}" --out "${FIG_OUT}"
python scripts/report_ablation_tables.py

echo "CSV : ${CSV_OUT}"
echo "Figs: ${FIG_OUT}/"
echo "Tables: docs/ablation_results_tables.md"
