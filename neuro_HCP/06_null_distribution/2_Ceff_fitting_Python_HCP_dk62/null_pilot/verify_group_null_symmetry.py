"""
Verify the null-model group-level fit converged close to symmetric, as
expected since all 10 synthetic subjects were generated from a symmetrized
(truly zero-skew) ground truth. A substantially asymmetric result here
means something upstream (preprocessing mismatch, sign convention, wrong
GCONST) is wrong and must be fixed before running subject-level fits.

Author: Juan Manuel Monti
Date: 2026
"""
import sys
from pathlib import Path

import numpy as np
import scipy.io

NULL_MODEL_ROOT = Path(__file__).resolve().parents[2]
REAL_HCP_DIR = NULL_MODEL_ROOT.parent  # 06_null_distribution lives directly inside FDT_Calculations_HCP/

NULL_GROUP_FILE = Path(__file__).resolve().parent / (
    "Hopf_Params_Group_REST1_NULL_Ceffnorm_[1]_Tau_[2]_nstarts_[1]_loss_[mse_norm]_dk62.mat"
)
REAL_GROUP_FILE = (
    REAL_HCP_DIR / "Hopf_params_subjects_dk62"
    / "Hopf_Params_Subjects_REST1_Ceffnorm_[1]_Tau_[2]_Freqs_[subject]_nstarts_[10]_loss_[mse_norm]_dk62.mat"
)


def main():
    Ceff_group_null = scipy.io.loadmat(str(NULL_GROUP_FILE))["Ceff_group"]
    null_asym = np.max(np.abs(Ceff_group_null - Ceff_group_null.T))

    d_real = scipy.io.loadmat(str(REAL_GROUP_FILE))
    real_asym_per_subj = [
        np.max(np.abs(C - C.T)) for C in d_real["Ceff_sub"][:10]
    ]
    real_asym = float(np.mean(real_asym_per_subj))

    print(f"Null group Ceff  max|C - C.T| = {null_asym:.5f}")
    print(f"Real per-subject max|C - C.T| (mean over first 10) = {real_asym:.5f}")
    print(f"Ratio (null / real) = {null_asym / real_asym:.4f}")

    if null_asym > 0.5 * real_asym:
        print(
            "\nWARNING: null group Ceff asymmetry is not clearly small relative "
            "to real subject-level asymmetry — investigate before running the "
            "subject-level null fit."
        )
    else:
        print("\nOK: null group Ceff is substantially more symmetric than real "
              "fitted Ceff, as expected for a fit on symmetrized-ground-truth data.")


if __name__ == "__main__":
    main()
