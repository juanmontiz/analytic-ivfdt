"""
Analytic sanity check for the null-model pipeline: symmetrizing a real
subject's Ceff_sub and recomputing I_infty^skew in closed form (no
simulation, no fitting) must give exactly zero, for every one of the 10
pilot subjects. See docs/superpowers/specs/2026-07-28-null-model-pipeline-design.md.

Method: reuse the real pipeline's own construct_matrix_A / compute_all_nodes
/ global_iv_fdt_metrics (never reimplemented here) to evaluate I_infty^skew
directly from a subject's fitted Ceff and its symmetrized counterpart, with
no intervening simulation or fitting step.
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
REAL_HCP_DIR = NULL_MODEL_ROOT.parent  # 06_null_distribution now lives directly inside FDT_Calculations_HCP/


from fdt.ivfdt_metrics import (
    construct_matrix_A,
    compute_all_nodes,
    global_iv_fdt_metrics,
)

GCONST = 1.0
N_TEST_SUBJECTS = 10

PARAMS_FILE = (
    REAL_HCP_DIR / "Hopf_params_subjects_dk62"
    / "Hopf_Params_Subjects_REST1_Ceffnorm_[1]_Tau_[2]_Freqs_[subject]_nstarts_[10]_loss_[mse_norm]_dk62.mat"
)


def analytic_skew_sym(a_vec, sigma_vec, omega, Ceff):
    Q = np.diag(np.concatenate([sigma_vec, sigma_vec]) ** 2)
    Gamma = -construct_matrix_A(a_vec, omega, Ceff, GCONST)
    res_node = compute_all_nodes(Gamma, Q, block="x", check_stability=True)
    res_global = global_iv_fdt_metrics(
        res_node["I_inf_var"], block="x", I_inf_raw=res_node["I_inf"]
    )
    return res_global["I_skew_RMS"], res_global["I_sym_RMS"]


def main():
    d = scipy.io.loadmat(str(PARAMS_FILE))
    a_all = d["a_sub"]
    sigma_all = d["sigma_sub"]
    f_diff_all = d["f_diff_sub"]
    Ceff_all = d["Ceff_sub"]

    print(f"{'subj':>4}  {'skew_RMS(real Ceff)':>20}  {'skew_RMS(symmetrized)':>22}")
    max_sym_skew = 0.0
    for isub in range(N_TEST_SUBJECTS):
        a_vec = a_all[isub]
        sigma_vec = sigma_all[isub]
        omega = 2 * np.pi * f_diff_all[isub]
        Ceff = Ceff_all[isub]
        Ceff_sym = 0.5 * (Ceff + Ceff.T)

        skew_real, _ = analytic_skew_sym(a_vec, sigma_vec, omega, Ceff)
        skew_sym, _ = analytic_skew_sym(a_vec, sigma_vec, omega, Ceff_sym)
        max_sym_skew = max(max_sym_skew, abs(skew_sym))

        print(f"{isub:>4}  {skew_real:>20.6f}  {skew_sym:>22.3e}")

    assert max_sym_skew < 1e-10, (
        f"Symmetrized Ceff should give ~0 analytic skew, got max={max_sym_skew:.3e}"
    )
    print(
        f"\nPASS: max analytic skew_RMS from symmetrized Ceff = {max_sym_skew:.3e} "
        "(effectively zero) across all 10 pilot subjects."
    )


if __name__ == "__main__":
    main()
