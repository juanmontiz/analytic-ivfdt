#!/usr/bin/env bash
# Null arm (Wake/Sleep, dk62) for the conditions given on the command line.
#
# Usage (from anywhere):
#   bash run_null.sh W N3
#   nohup bash run_null.sh W N3 > null.log 2>&1 &
#
# Lag and subject restarts come from src/fdt/config.py (FIT_TAU, FIT_NSTARTS),
# so the null is fitted exactly like the real fits; override for one run with
#   FDT_FIT_TAU=... FDT_FIT_NSTARTS=... bash run_null.sh W N3
# The group seed always uses FDT_FIT_NSTARTS_GROUP (default 10), like the real
# group fit.
#
# Runs exactly the listed conditions and stops at the first failing step
# (set -e). Safe to kill and restart: the subject fit skips subjects whose
# output file already exists.
set -euo pipefail

if [[ $# -eq 0 ]]; then
  echo "usage: $0 COND [COND ...]   (W and/or N3)" >&2
  exit 2
fi

cd "$(dirname "$0")"
export PYTHONPATH="$(cd .. && pwd)/src${PYTHONPATH:+:$PYTHONPATH}"

# Resolve the configured values once and export them, so every step (and the --null-nstarts flag of the last two) agrees.
export FDT_FIT_TAU="${FDT_FIT_TAU:-$(python -c 'from fdt.config import FIT_TAU; print(FIT_TAU)')}"
export FDT_FIT_NSTARTS="${FDT_FIT_NSTARTS:-$(python -c 'from fdt.config import FIT_NSTARTS; print(FIT_NSTARTS)')}"
export FDT_FIT_NSTARTS_GROUP="${FDT_FIT_NSTARTS_GROUP:-10}"
echo "Tau=$FDT_FIT_TAU  subject nstarts=$FDT_FIT_NSTARTS  group nstarts=$FDT_FIT_NSTARTS_GROUP"

for COND in "$@"; do
  echo "==== $COND start $(date '+%F %T')"
  python 1_Simulate_synthetic_data/simulate_null_hopf_full.py "$COND"
  python 1_Simulate_synthetic_data/write_null_freqs_full.py "$COND"
  python 2_Ceff_fitting_Python_WakeSleep_dk62/null_full/setup_task_symlinks.py "$COND"
  (
    cd 2_Ceff_fitting_Python_WakeSleep_dk62/null_full
    python Ceff_fitting_group_WakeSleep_dk62_v6_full.py "$COND"
    python Ceff_fitting_subject_WakeSleep_dk62_v6_full.py "$COND"
    python merge_and_cleanup.py "$COND"
  )
  python 3_null_distribution/compute_null_ratios_full.py "$COND" --null-nstarts "$FDT_FIT_NSTARTS"
  python 3_null_distribution/plot_null_vs_real_full.py "$COND" --null-nstarts "$FDT_FIT_NSTARTS"
  echo "==== $COND done $(date '+%F %T')"
done
# Report over every condition with results for this configuration
python 3_null_distribution/make_report.py --null-nstarts "$FDT_FIT_NSTARTS"
echo "==== all done: $*"
