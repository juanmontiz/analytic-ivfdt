#!/usr/bin/env bash
#
# Rebuild the symbolic links that make the external HCP data visible inside the
# working tree.
#
# HCP data are not part of this repository (see README "Data availability"). Point
# FDT_DATA_ROOT at your own copy (see config.py for the default and for the
# subtree layout expected):
#
#     export FDT_DATA_ROOT=/scratch/$USER/hcp_dk62
#     ./setup_data_links.sh
#
# Design: 00_HCP_TS_and_Hopf_parameters/ is the primary external boundary -- all
# current inputs are reached through it, and everything else links relatively
# into it, so moving the data (e.g. to a cluster) means fixing one place.
#
# One exception remains: 06_null_distribution/Hopf_params_subjects_dk62/ holds 32
# links to the superseded MATLAB-era fits (SUBTREES['ceff_matlab']). Nothing in
# the live pipeline reads them any more -- the pilot was migrated to the
# nstarts=10 fits on 2026-09-08 -- so they are vestigial and are kept only so the
# 2026-07-29 null-arm history remains reproducible. They can be dropped once that
# is no longer wanted, which would leave a single external boundary.
#
#   --check   report what would change, create nothing
#   --force   replace existing links without asking
#
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
# Use this project's own src/fdt (no install needed).
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"

CHECK=0; FORCE=0
for a in "$@"; do
  case "$a" in
    --check) CHECK=1 ;;
    --force) FORCE=1 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

# ---------------------------------------------------------------------------
# Resolve DATA_ROOT through config.py so there is exactly one definition of it.
# ---------------------------------------------------------------------------
DATA_ROOT="$(python3 -c 'from fdt.config import DATA_ROOT; print(DATA_ROOT)')"

if [[ ! -d "$DATA_ROOT" ]]; then
  cat >&2 <<EOF
ERROR: data root does not exist:
    $DATA_ROOT

The HCP time series and SC are not shipped with this repository. Download them
(Zenodo, doi:10.5281/zenodo.14508469; see README "Data availability") and point
FDT_DATA_ROOT at your copy, which must contain the subtrees listed by:

    python3 -m fdt.config
EOF
  exit 1
fi

echo "DATA_ROOT = $DATA_ROOT"
[[ $CHECK -eq 1 ]] && echo "(--check: nothing will be created)"

created=0; kept=0; fixed=0; missing=0

# link <target-abs-or-rel> <link-path>
link() {
  local target="$1" linkpath="$2" dir
  dir="$(dirname "$linkpath")"
  # resolve the target as seen from the link's directory
  local resolved="$target"
  [[ "$target" != /* ]] && resolved="$dir/$target"
  if [[ ! -e "$resolved" ]]; then
    echo "  MISSING SOURCE  $linkpath -> $target"; missing=$((missing+1)); return
  fi
  if [[ -L "$linkpath" ]]; then
    if [[ "$(readlink "$linkpath")" == "$target" ]]; then kept=$((kept+1)); return; fi
    [[ $CHECK -eq 1 ]] && { echo "  WOULD REPOINT   $linkpath"; fixed=$((fixed+1)); return; }
    ln -sfn "$target" "$linkpath"; fixed=$((fixed+1)); return
  fi
  if [[ -e "$linkpath" ]]; then
    echo "  SKIP (real file, not a link)  $linkpath"; return
  fi
  [[ $CHECK -eq 1 ]] && { echo "  WOULD CREATE    $linkpath"; created=$((created+1)); return; }
  mkdir -p "$dir"; ln -s "$target" "$linkpath"; created=$((created+1))
}

# link every *.mat in an external subtree into a project directory
link_subtree() {                      # <subtree-key> <dest-dir> [glob]
  local key="$1" dest="$2" glob="${3:-*.mat}" rel src
  rel="$(python3 -c "from fdt.config import SUBTREES; print(SUBTREES['$key'])")"
  src="$DATA_ROOT/$rel"
  if [[ ! -d "$src" ]]; then
    echo "  MISSING SUBTREE $key -> $rel"; missing=$((missing+1)); return
  fi
  shopt -s nullglob
  local n=0
  for f in "$src"/$glob; do link "$f" "$dest/$(basename "$f")"; n=$((n+1)); done
  shopt -u nullglob
  # A glob that matches nothing is the dangerous case: no link is made, any
  # stale links already in $dest survive, and without this the script would
  # report success while the pipeline keeps reading the previous lag's fits.
  if [[ $n -eq 0 ]]; then
    echo "  NO MATCH        $key: no file in $rel matches"
    echo "                  $glob"
    missing=$((missing+1))
  fi
}

echo "-- 00_HCP_TS_and_Hopf_parameters (the single external boundary)"
link_subtree raw_ts   "00_HCP_TS_and_Hopf_parameters/0_HCP_TS_raw_dk62"
link_subtree freqs    "00_HCP_TS_and_Hopf_parameters/1_Freqs_Python_HCP_dk62"
# Only the subject-level, Ceffnorm=1, subject-frequency fits: that is what the
# pipeline reads. Linking the Group and Ceffnorm=0 variants as well would put 48
# files in Hopf_params_subjects_dk62/ instead of 16 and make "which parameters
# are canonical" ambiguous -- the failure mode that silently broke 04 on
# 2026-09-08 when that directory's contents changed.
# The lag comes from fdt.config.FIT_TAU, so the links and the notebooks cannot
# drift apart: switching the pipeline to another lag is one edit there (or
# `export FDT_FIT_TAU=3`) followed by a re-run of this script.
FIT_TAU="$(python3 -c 'from fdt.config import FIT_TAU; print(FIT_TAU)')"
echo "   fitting lag: Tau_[$FIT_TAU]"
CEFF_GLOB="Hopf_Params_Subjects_*_Ceffnorm_[[]1[]]_Tau_[[]${FIT_TAU}[]]_Freqs_[[]subject[]]_*.mat"
link_subtree ceff_n10 "00_HCP_TS_and_Hopf_parameters/2_Ceff_fitting_Python_HCP_dk62/Ceff_multistart_1" "$CEFF_GLOB"
link_subtree ceff_n20 "00_HCP_TS_and_Hopf_parameters/2_Ceff_fitting_Python_HCP_dk62/Ceff_multistart_1" "$CEFF_GLOB"

echo "-- superseded MATLAB-era fits used by the null arm (subject-level only)"
link_subtree ceff_matlab "06_null_distribution/Hopf_params_subjects_dk62" 'Hopf_Params_Subjects_*.mat'

# --------------------------------------------------------------------------
# Everything below links *relatively into the tree*, never outside it.
# --------------------------------------------------------------------------
FREQS_REL="../00_HCP_TS_and_Hopf_parameters/1_Freqs_Python_HCP_dk62"
CEFF_REL="../00_HCP_TS_and_Hopf_parameters/2_Ceff_fitting_Python_HCP_dk62/Ceff_multistart_1"

echo "-- fitted parameters visible at the project root"
for f in 00_HCP_TS_and_Hopf_parameters/2_Ceff_fitting_Python_HCP_dk62/Ceff_multistart_1/*.mat; do
  [[ -e "$f" ]] || continue
  link "$CEFF_REL/$(basename "$f")" "Hopf_params_subjects_dk62/$(basename "$f")"
done

echo "-- stage inputs"
for t in EMOTION GAMBLING LANGUAGE MOTOR RELATIONAL REST1 SOCIAL WM; do
  link "$FREQS_REL/TS_prepro_${t}_dk62.mat" "01_stationarity_checks/TS_prepro_${t}_dk62.mat"
  link "../$FREQS_REL/TS_prepro_${t}_dk62.mat" "03_gof_independent_lag/HCP_dk62_TS_prepro/TS_prepro_${t}_dk62.mat"
done
link "$FREQS_REL/SC_dk62HARDIFULL.mat" "01_stationarity_checks/SC_dk62HARDIFULL.mat"

for t in REST1 WM RELATIONAL; do
  link "../$FREQS_REL/TS_prepro_${t}_dk62.mat"        "12_tau_sensitivity/code/TS_prepro_${t}_dk62.mat"
  link "../$FREQS_REL/Freqs_${t}_TS_prepro_dk62.mat"  "12_tau_sensitivity/code/Freqs_${t}_TS_prepro_dk62.mat"
done
link "../$FREQS_REL/SC_dk62HARDIFULL.mat" "12_tau_sensitivity/code/SC_dk62HARDIFULL.mat"

echo "-- null arm: NEW parameters visible inside 06_"
for f in Hopf_params_subjects_dk62/*nstarts_\[10\]*.mat; do
  [[ -e "$f" ]] || continue
  link "../../Hopf_params_subjects_dk62/$(basename "$f")" \
       "06_null_distribution/Hopf_params_subjects_dk62/$(basename "$f")"
done

echo
echo "created=$created  repointed=$fixed  already-correct=$kept  missing=$missing"
broken=$(find . -xtype l -not -path './z_Old_versions/*' | wc -l)
echo "broken links in the tree: $broken"
[[ $missing -gt 0 || $broken -gt 0 ]] && exit 1
exit 0
