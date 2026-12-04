#!/usr/bin/env bash
# Null arm at tau=3, nstarts=10, for the tasks given on the command line only.
#
# Usage (from anywhere):
#   nohup bash run_null_tau3.sh WM RELATIONAL > null_tau3.log 2>&1 &
#
# Fewer subjects: set N_SUBJECTS to fit and compare only that many (the same
# seeded draw for every task, see null_subset.py). Fits go to
# 2_Ceff_fitting_Python_HCP_dk62/null_N/, results to 3_null_distribution/output/null_N/:
#   N_SUBJECTS=200 nohup bash run_null_tau3.sh WM RELATIONAL > null_tau3_n200.log 2>&1 &
# For a task already fitted in full, don't refit -- take the subset from it:
#   (cd 2_Ceff_fitting_Python_HCP_dk62/null_full && python take_subset_from_full.py REST1 --n-subjects 200)
#
# Runs exactly the listed tasks and stops -- it never moves on to another one.
# Stops at the first failing step (set -e). Safe to kill and restart: the
# subject-level fit skips subjects whose output file already exists.
set -euo pipefail

if [[ $# -eq 0 ]]; then
  echo "usage: $0 TASK [TASK ...]   (e.g. WM RELATIONAL)" >&2
  exit 2
fi

cd "$(dirname "$0")"

# Subject fit and merge default to nstarts=1, and steps 6b/7 to
# --null-nstarts 1, so all three must be set explicitly. The group seed is
# always 10, independent of the subject-level restart count.
export FDT_FIT_TAU=3 FDT_FIT_NSTARTS=10 FDT_FIT_NSTARTS_GROUP=10
NULL_NSTARTS=10

N_ARGS=()
if [[ -n "${N_SUBJECTS:-}" ]]; then
  N_ARGS=(--n-subjects "$N_SUBJECTS")
fi

for TASK in "$@"; do
  echo "==== $TASK start $(date '+%F %T')"
  python 1_Simulate_synthetic_data/simulate_null_hopf_full.py "$TASK"
  python 1_Simulate_synthetic_data/write_null_freqs_full.py "$TASK"
  python 2_Ceff_fitting_Python_HCP_dk62/null_full/setup_task_symlinks.py "$TASK"
  (
    cd 2_Ceff_fitting_Python_HCP_dk62/null_full
    python Ceff_fitting_group_HCP_v6_full.py "$TASK"      # ~30 s
    python Ceff_fitting_subject_HCP_v6_full.py "$TASK" "${N_ARGS[@]}"   # ~7 h for 968, ~1.5 h for 200
    python merge_and_cleanup.py "$TASK" "${N_ARGS[@]}"
  )
  python 3_null_distribution/compute_null_ratios_full.py "$TASK" --null-nstarts "$NULL_NSTARTS" "${N_ARGS[@]}"
  python 3_null_distribution/plot_null_vs_real_full.py "$TASK" --null-nstarts "$NULL_NSTARTS" "${N_ARGS[@]}"
  echo "==== $TASK done $(date '+%F %T')"
done
# Report over every task with results for this configuration (not only the ones just run)
python 3_null_distribution/make_report.py --null-nstarts "$NULL_NSTARTS" "${N_ARGS[@]}"
echo "==== all done: $*"
