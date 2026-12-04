#!/usr/bin/env python3
"""
================================================================================
Null-Model Skew/Sym Ratio Comparison (10-Subject Pilot, REST1) - v1
================================================================================

Recomputes I_infty^skew / I_infty^sym from the null-model's refit Ceff_sub
(10 subjects, REST1, symmetrized-ground-truth pipeline) and compares the
resulting ratio distribution to the real 968-subject REST1 distribution.
See docs/superpowers/specs/2026-07-28-null-model-pipeline-design.md.

This is the reviewed, frozen pilot; see compute_null_ratios_full.py for the
full-cohort, any-task successor derived from it.

Author: Juan Manuel Monti
Date: 2026

--------------------------------------------------------------------------------
Usage:
    python compute_null_ratios.py

Prerequisites:
    - Null-model group + subject fits for REST1 in
      2_Ceff_fitting_Python_HCP_dk62/null_pilot/.

Input Files:
    - Hopf_params_subjects_dk62/Hopf_Params_Subjects_REST1_..._nstarts_[10]_loss_[mse_norm]_dk62.mat : real a/sigma/f_diff
    - FDT_Metrics_HCP/Subjects/Ivar_metrics_Subjects_REST1_..._nstarts_[10]_loss_[mse_norm]_dk62.mat : real skew/sym RMS
    - null_pilot/Hopf_Params_Sub_*_REST1_NULL_...dk62.mat : 10 null Ceff_sub fits

Output Files (written to output/):
    - null_vs_real_REST1_ratio_summary.txt

================================================================================
"""

# Use this project's own src/fdt (no install needed).
import sys as _sys
from pathlib import Path as _Path
for _p in _Path(__file__).resolve().parents:
    if (_p / "src" / "fdt").is_dir():
        _sys.path.insert(0, str(_p / "src"))
        break

import sys
from pathlib import Path

import numpy as np
import scipy.io

NULL_MODEL_ROOT = Path(__file__).resolve().parent.parent
REAL_HCP_DIR = NULL_MODEL_ROOT.parent  # 06_null_distribution lives directly inside FDT_Calculations_HCP/


from fdt.ivfdt_metrics import (
    construct_matrix_A,
    compute_all_nodes,
    global_iv_fdt_metrics,
)

# ==============================================================================
# Configuration Parameters
# ==============================================================================

GCONST = 1.0
N_TEST_SUBJECTS = 10

NULL_PILOT_DIR = NULL_MODEL_ROOT / "2_Ceff_fitting_Python_HCP_dk62" / "null_pilot"
REAL_PARAMS_FILE = (
    NULL_MODEL_ROOT / "Hopf_params_subjects_dk62"
    / "Hopf_Params_Subjects_REST1_Ceffnorm_[1]_Tau_[2]_Freqs_[subject]_nstarts_[10]_loss_[mse_norm]_dk62.mat"
)
REAL_METRICS_FILE = (
    REAL_HCP_DIR / "FDT_Metrics_HCP" / "Subjects"
    / "Ivar_metrics_Subjects_REST1_Ceffnorm_[1]_Tau_[2]_Freqs_[subject]_nstarts_[10]_loss_[mse_norm]_dk62.mat"
)
OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def skew_sym_ratio(a_vec, sigma_vec, omega, Ceff):
    """
    Closed-form I_infty^skew_RMS and I_infty^sym_RMS for one subject, via
    the same recipe as the real pipeline (construct_matrix_A ->
    compute_all_nodes -> global_iv_fdt_metrics, block='x'). Never the
    incomplete compute_all_global() convenience wrapper, which omits sym.

    Parameters
    ----------
    a_vec, sigma_vec, omega : (N,) arrays
    Ceff : (N, N) array
        Effective connectivity (real fitted, or null refit).

    Returns
    -------
    skew_RMS, sym_RMS : float
    """
    Q = np.diag(np.concatenate([sigma_vec, sigma_vec]) ** 2)
    Gamma = -construct_matrix_A(a_vec, omega, Ceff, GCONST)
    res_node = compute_all_nodes(Gamma, Q, block="x", check_stability=True)
    res_global = global_iv_fdt_metrics(
        res_node["I_inf_var"], block="x", I_inf_raw=res_node["I_inf"]
    )
    return res_global["I_skew_RMS"], res_global["I_sym_RMS"]


def _scalar_int(x):
    """Pull a plain Python int out of a scipy.io.loadmat scalar/array field."""
    return int(np.asarray(x).flatten()[0])


def _separation_verdict(sample_max, sample_min, real_p25, real_p75, label):
    """Same SEPARATED/OVERLAP/UNEXPECTED logic, parameterized so it can be
    run on both the original and the denominator-matched ratio."""
    if sample_max < real_p25:
        return (
            f"\n{label}: SEPARATED — sample's max is below the real distribution's "
            "25th percentile — the observed ratio is not explained by fitting noise "
            "alone at this pilot's resolution (n=10 null draws)."
        )
    elif sample_min > real_p75:
        return (
            f"\n{label}: UNEXPECTED — sample exceeds the real distribution — "
            "investigate before drawing any conclusion."
        )
    else:
        return (
            f"\n{label}: OVERLAP — null and real distributions overlap at this "
            "pilot's resolution (n=10). Scale up (more draws/subject or more "
            "subjects) before drawing a conclusion — do not force a p-value out "
            "of n=10."
        )


def main():
    d_real = scipy.io.loadmat(str(REAL_PARAMS_FILE))
    a_all, sigma_all, f_diff_all = d_real["a_sub"], d_real["sigma_sub"], d_real["f_diff_sub"]

    d_metrics = scipy.io.loadmat(str(REAL_METRICS_FILE))
    real_skew = d_metrics["I_inf_var_global_skew_RMS_sub"].flatten()
    real_sym = d_metrics["I_inf_var_global_sym_RMS_sub"].flatten()
    real_ratios = real_skew / real_sym

    # NOTE: [1], [2], [subject] are literal filename substrings, not glob
    # character classes — Path.glob treats unescaped [...] as a character
    # class, so each bracket pair must be escaped as [[]...[]] (confirmed
    # empirically during Task 6: the unescaped form silently matches zero
    # files instead of raising, which would have made this assertion's
    # failure message misleading).
    null_files = sorted(
        NULL_PILOT_DIR.glob(
            "Hopf_Params_Sub_*_REST1_NULL_Ceffnorm_[[]1[]]_Tau_[[]2[]]_Freqs_[[]subject[]]_*.mat"
        )
    )
    assert len(null_files) == N_TEST_SUBJECTS, (
        f"Expected {N_TEST_SUBJECTS} null subject files, found {len(null_files)}"
    )

    null_skew, null_sym, null_ratios, null_ratios_dmatched, sids = [], [], [], [], []
    for f in null_files:
        d_null = scipy.io.loadmat(str(f))
        Ceff_null = d_null["Ceff_sub"]
        # Index the real per-subject params/metrics by this null fit's OWN
        # stored subject_id, not by loop position — subject_id is what
        # actually survived the Hurwitz-stability guard upstream (Task 2),
        # and positional indexing would silently mispair subjects if a
        # future run ever skips one (see docs/.../final-review-fix-report.md
        # Finding 3). Today all 10 pilot subjects are stable and
        # subject_id == loop position for every file, so this is a no-op
        # numerically.
        sid = _scalar_int(d_null["subject_id"])
        sids.append(sid)

        a_vec, sigma_vec = a_all[sid], sigma_all[sid]
        omega = 2 * np.pi * f_diff_all[sid]
        skew_RMS, sym_RMS = skew_sym_ratio(a_vec, sigma_vec, omega, Ceff_null)
        ratio = skew_RMS / sym_RMS
        ratio_dmatched = skew_RMS / real_sym[sid]

        null_skew.append(skew_RMS)
        null_sym.append(sym_RMS)
        null_ratios.append(ratio)
        null_ratios_dmatched.append(ratio_dmatched)
        print(f"  null subj sid={sid}: skew_RMS={skew_RMS:.5f}  sym_RMS={sym_RMS:.5f}  "
              f"ratio={ratio:.5f}  real_sym_RMS[sid]={real_sym[sid]:.5f}  "
              f"ratio_dmatched={ratio_dmatched:.5f}")

    null_skew = np.array(null_skew)
    null_sym = np.array(null_sym)
    null_ratios = np.array(null_ratios)
    null_ratios_dmatched = np.array(null_ratios_dmatched)

    real_p25, real_p75 = np.percentile(real_ratios, 25), np.percentile(real_ratios, 75)

    lines = []

    # --- Original ratio (null's own sym_RMS in the denominator) ---
    lines.append(f"Null sample (n={len(null_ratios)}):  "
                  f"mean={null_ratios.mean():.5f}  std={null_ratios.std():.5f}  "
                  f"min={null_ratios.min():.5f}  max={null_ratios.max():.5f}")
    lines.append(f"Real REST1 (n={len(real_ratios)}):  "
                  f"median={np.median(real_ratios):.5f}  "
                  f"IQR=[{real_p25:.5f},{real_p75:.5f}]  "
                  f"min={real_ratios.min():.5f}  max={real_ratios.max():.5f}")
    lines.append(_separation_verdict(
        null_ratios.max(), null_ratios.min(), real_p25, real_p75,
        "ORIGINAL RATIO (null sym_RMS denominator)",
    ))

    # --- Finding 1: skew_RMS and sym_RMS distributions, separately ---
    lines.append(
        "\n--- skew_RMS / sym_RMS distributions (separately, not as a ratio) ---"
    )
    lines.append(f"Null skew_RMS  (n={len(null_skew)}):  "
                  f"mean={null_skew.mean():.5f}  std={null_skew.std():.5f}  "
                  f"min={null_skew.min():.5f}  max={null_skew.max():.5f}")
    lines.append(f"Null sym_RMS   (n={len(null_sym)}):  "
                  f"mean={null_sym.mean():.5f}  std={null_sym.std():.5f}  "
                  f"min={null_sym.min():.5f}  max={null_sym.max():.5f}")
    lines.append(f"Real skew_RMS  (n={len(real_skew)}):  "
                  f"median={np.median(real_skew):.5f}  "
                  f"IQR=[{np.percentile(real_skew,25):.5f},{np.percentile(real_skew,75):.5f}]  "
                  f"min={real_skew.min():.5f}  max={real_skew.max():.5f}")
    lines.append(f"Real sym_RMS   (n={len(real_sym)}):  "
                  f"median={np.median(real_sym):.5f}  "
                  f"IQR=[{np.percentile(real_sym,25):.5f},{np.percentile(real_sym,75):.5f}]  "
                  f"min={real_sym.min():.5f}  max={real_sym.max():.5f}")
    # Paired ratio per subject, then median -- not mean(null)/median(real),
    # which would mix a population statistic with a per-subject one across
    # potentially different subject sets. This matches the coherent
    # paired-median statistic used in compute_null_ratios_full.py.
    sym_ratio_null_to_real = float(np.median(null_sym / real_sym[sids]))
    lines.append(
        f"Null sym_RMS runs ~{sym_ratio_null_to_real:.2f}x the same subject's real "
        "sym_RMS, paired median — confirms the denominator is not matched between arms."
    )

    # --- Finding 1: denominator-matched cross-check ---
    lines.append(
        "\n--- Denominator-matched cross-check: null_skew_RMS / real_sym_RMS[same subject] ---"
    )
    lines.append(f"Null sample, denom-matched (n={len(null_ratios_dmatched)}):  "
                  f"mean={null_ratios_dmatched.mean():.5f}  "
                  f"std={null_ratios_dmatched.std():.5f}  "
                  f"min={null_ratios_dmatched.min():.5f}  "
                  f"max={null_ratios_dmatched.max():.5f}")
    lines.append(_separation_verdict(
        null_ratios_dmatched.max(), null_ratios_dmatched.min(), real_p25, real_p75,
        "DENOMINATOR-MATCHED RATIO (real sym_RMS[same subject] denominator)",
    ))

    # --- Finding 2: caveats, always printed ---
    lines.append("\n--- Caveats ---")
    lines.append(
        "1. n=10 null draws limits statistical resolution: any SEPARATED verdict "
        "above is not a p-value: it means the null sample's max is below the real "
        "distribution's 25th percentile at n=10, not that the two populations are "
        "provably disjoint. Scaling up the number of null draws (more subjects "
        "and/or more stochastic realizations per subject) would sharpen this."
    )
    lines.append(
        "2. Denominator mismatch (Finding 1): the null refit's sym_RMS runs "
        "systematically larger than the real fit's sym_RMS for the same subjects "
        "(see ratio above), so part of the ORIGINAL RATIO separation is a "
        "denominator artifact rather than a pure skew-magnitude difference. The "
        "DENOMINATOR-MATCHED RATIO above (null skew_RMS / that subject's own real "
        "sym_RMS) is the more conservative comparison and should be used when "
        "sizing the reported separation."
    )
    lines.append(
        "3. Perfectly-specified null model: the null's synthetic data is generated "
        "from exactly the model class (linear Hopf) the fitter assumes, so the null "
        "fits reach a lower final loss than the real fits, which fit real, "
        "imperfectly-specified data (verified: mean final loss for the same 10 "
        "subjects is lower for the null in 9/10 cases). The null therefore likely "
        "under-samples whatever noise accumulates from model misspecification in "
        "the real fits — it is a best-case / lower-bound noise floor, not a fully "
        "general one."
    )

    summary = "\n".join(lines)
    print("\n" + summary)

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / "null_vs_real_REST1_ratio_summary.txt"
    out_path.write_text(summary + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
