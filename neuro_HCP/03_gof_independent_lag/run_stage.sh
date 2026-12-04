#!/usr/bin/env bash
# Stage 03 end to end: held-out-lag GoF, plots, report.
# Needs 02_gof_fixed_lag/output/GoF_*.npz for the same FIT_TAU / FIT_TAG.
set -euo pipefail
cd "$(dirname "$0")"
export MPLBACKEND=Agg
python3 compute_independent_lag_gof.py
python3 plot_independent_lag_comparison.py
python3 plot_independent_lag_heatmap.py
python3 make_report.py
