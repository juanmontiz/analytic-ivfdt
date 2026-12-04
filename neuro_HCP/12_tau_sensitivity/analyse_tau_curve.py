"""
Selection criterion for the lag Tau in the Ceff fitting.

Method
------
The Ceff fit minimises a loss over two targets: FC (zero-lag) and COV_tau
(lagged). Increasing Tau makes COV_tau less redundant with FC and increases the
antisymmetric structure available to the fit -- but at some lag the fit itself
starts to degrade. The criterion implemented here is:

    choose the largest Tau at which the FC fit quality is not degraded.

FC is the right diagnostic because **it is the same target at every Tau** --
only the COV_tau term of the loss changes. r_COVtau cannot be compared across
Tau, because the target itself changes with Tau.

For each candidate Tau the script reports, paired over the same subjects:

    rho_brk = I_skew_RMS / (I_skew_RMS + I_sym_RMS)   (the reported quantity)
    I_skew_RMS, I_sym_RMS                             (which component moves)
    r_FC   and  Delta r_FC vs the reference Tau       (fit-quality diagnostic)
    mse_FC and  Delta mse_FC vs the reference Tau     (second fit diagnostic)

Both fit diagnostics are reported because they can disagree: a small drop in
r_FC with a simultaneous *improvement* in mse_FC is not convincing evidence of
degradation, and the criterion should not be applied to r_FC alone.

Inputs
------
    - reference (production) fit:
      Hopf_params_subjects_dk62/Hopf_Params_Subjects_{TASK}_..._Tau_[{REF_TAU}]_..._dk62.mat
    - candidate fits, per subject:
      12_tau_sensitivity/code/Hopf_Params_Sub_{NNN}_{TASK}_..._Tau_[{tau}]_..._dk62.mat

Outputs
-------
    output/tau_curve_{TASK}.csv    the table
    output/tau_curve_{TASK}.png/.pdf   the figure

Usage
-----
    python analyse_tau_curve.py [TASK]

Author: Juan Manuel Monti
Date: 2026
"""

# Use this project's own src/fdt (no install needed).
import sys as _sys
from pathlib import Path as _Path
for _p in _Path(__file__).resolve().parents:
    if (_p / "src" / "fdt").is_dir():
        _sys.path.insert(0, str(_p / "src"))
        break

import re
import sys
import glob
from pathlib import Path

import numpy as np
import scipy.io
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent


from fdt.ivfdt_metrics import (  # noqa: E402
    construct_matrix_A, compute_all_nodes, global_iv_fdt_metrics,
)

GCONST = 1.0
TR = 0.72
NPARCELS = 62
TASK = sys.argv[1] if len(sys.argv) > 1 else "REST1"
REF_TAU = 2
CANDIDATE_TAUS = (3, 4, 5, 6)
FIT_TAG = "nstarts_[10]_loss_[mse_norm]"
OUT = HERE / "output"


def skew_sym(a_vec, sigma_vec, omega, Ceff):
    """I_skew_RMS, I_sym_RMS -- same recipe as the production pipeline."""
    Q = np.diag(np.concatenate([sigma_vec, sigma_vec]) ** 2)
    Gamma = -construct_matrix_A(a_vec, omega, Ceff, GCONST)
    node = compute_all_nodes(Gamma, Q, block="x", check_stability=True)
    glob_ = global_iv_fdt_metrics(node["I_inf_var"], block="x", I_inf_raw=node["I_inf"])
    return glob_["I_skew_RMS"], glob_["I_sym_RMS"]


def main():
    iu, ju = np.triu_indices(NPARCELS, k=1)
    ref_file = (
        PROJECT / "Hopf_params_subjects_dk62"
        / f"Hopf_Params_Subjects_{TASK}_Ceffnorm_[1]_Tau_[{REF_TAU}]_Freqs_[subject]_{FIT_TAG}_dk62.mat"
    )
    ref = scipy.io.loadmat(str(ref_file))

    table = []
    ref_rho = ref_rfc = ref_mse = None
    for tau in CANDIDATE_TAUS:
        pat = str(HERE / "code" /
                  f"Hopf_Params_Sub_*_{TASK}_Ceffnorm_[[]1[]]_Tau_[[]{tau}[]]_Freqs_[[]subject[]]_{FIT_TAG.replace('[','[[]').replace(']','[]]')}_dk62.mat")
        files = sorted(glob.glob(pat))
        if not files:  # fall back to a looser glob
            files = sorted(glob.glob(str(HERE / "code" / f"Hopf_Params_Sub_*_{TASK}_*Tau_[[]{tau}[]]*.mat")))
        if not files:
            print(f"  tau={tau}: no per-subject fits found, skipping")
            continue
        rows = []
        for f in files:
            sid = int(re.search(r"Sub_(\d+)", Path(f).name).group(1)) - 1
            d = scipy.io.loadmat(f)
            g = lambda k: (np.asarray(d[k], float)[0]
                           if np.asarray(d[k]).ndim == 3 else np.asarray(d[k], float))
            a = np.asarray(d["a_sub"], float).squeeze()
            sg = np.asarray(d["sigma_sub"], float).squeeze()
            om = 2 * np.pi * np.asarray(d["f_diff_sub"], float).squeeze()
            try:
                skN, syN = skew_sym(a, sg, om, g("Ceff_sub"))
                sk2, sy2 = skew_sym(
                    np.asarray(ref["a_sub"][sid], float).squeeze(),
                    np.asarray(ref["sigma_sub"][sid], float).squeeze(),
                    2 * np.pi * np.asarray(ref["f_diff_sub"][sid], float).squeeze(),
                    np.asarray(ref["Ceff_sub"][sid], float),
                )
            except Exception:
                continue
            FCe, FCs = g("FCemp_sub"), g("FCsim_sub")
            FCe2 = np.asarray(ref["FCemp_sub"][sid], float)
            FCs2 = np.asarray(ref["FCsim_sub"][sid], float)
            rows.append((
                skN / (skN + syN), sk2 / (sk2 + sy2), skN, sk2, syN, sy2,
                np.corrcoef(FCe[iu, ju], FCs[iu, ju])[0, 1],
                np.corrcoef(FCe2[iu, ju], FCs2[iu, ju])[0, 1],
                np.mean((FCe[iu, ju] - FCs[iu, ju]) ** 2),
                np.mean((FCe2[iu, ju] - FCs2[iu, ju]) ** 2),
            ))
        R = np.array(rows)
        if ref_rho is None:
            ref_rho, ref_rfc, ref_mse = R[:, 1].mean(), R[:, 7].mean(), R[:, 9].mean()
            table.append(dict(tau=REF_TAU, lag=REF_TAU * TR, n=len(R), rho=ref_rho,
                              d_rho=0.0, skew=R[:, 3].mean(), sym=R[:, 5].mean(),
                              rfc=ref_rfc, d_rfc=0.0, p_rfc=np.nan,
                              mse=ref_mse, d_mse=0.0))
        table.append(dict(
            tau=tau, lag=tau * TR, n=len(R), rho=R[:, 0].mean(),
            d_rho=100 * (R[:, 0].mean() - R[:, 1].mean()) / R[:, 1].mean(),
            skew=R[:, 2].mean(), sym=R[:, 4].mean(),
            rfc=R[:, 6].mean(), d_rfc=(R[:, 6] - R[:, 7]).mean(),
            p_rfc=stats.ttest_rel(R[:, 6], R[:, 7]).pvalue,
            mse=R[:, 8].mean(),
            d_mse=100 * (R[:, 8].mean() - R[:, 9].mean()) / R[:, 9].mean()))

    OUT.mkdir(exist_ok=True)
    hdr = ("tau,lag_s,n_subjects,rho_brk,d_rho_pct,I_skew,I_sym,"
           "r_FC,d_r_FC,p_r_FC,mse_FC,d_mse_FC_pct")
    lines = [hdr] + [
        f"{t['tau']},{t['lag']:.2f},{t['n']},{t['rho']:.8f},{t['d_rho']:+.2f},"
        f"{t['skew']:.8g},{t['sym']:.8g},{t['rfc']:.6f},{t['d_rfc']:+.6f},"
        f"{t['p_rfc']:.3e},{t['mse']:.8f},{t['d_mse']:+.3f}" for t in table]
    (OUT / f"tau_curve_{TASK}.csv").write_text("\n".join(lines) + "\n")

    print(f"{'tau':>4}{'lag(s)':>8}{'rho_brk':>11}{'vs ref':>9}{'I_skew':>11}"
          f"{'I_sym':>10}{'r_FC':>9}{'dr_FC':>9}{'p':>10}{'mse_FC%':>9}")
    print("-" * 92)
    for t in table:
        p = "--" if np.isnan(t["p_rfc"]) else f"{t['p_rfc']:.1e}"
        d = "--" if t["tau"] == REF_TAU else f"{t['d_rho']:+.1f}%"
        dr = "--" if t["tau"] == REF_TAU else f"{t['d_rfc']:+.4f}"
        dm = "--" if t["tau"] == REF_TAU else f"{t['d_mse']:+.2f}%"
        print(f"{t['tau']:>4}{t['lag']:>8.2f}{t['rho']:>11.6f}{d:>9}"
              f"{t['skew']:>11.6g}{t['sym']:>10.5g}{t['rfc']:>9.4f}{dr:>9}{p:>10}{dm:>9}")

    # ---- figure -------------------------------------------------------------
    taus = np.array([t["tau"] for t in table]); lags = np.array([t["lag"] for t in table])
    rho = np.array([t["rho"] for t in table]);  rfc = np.array([t["rfc"] for t in table])
    drfc = np.array([t["d_rfc"] for t in table]); pr = np.array([t["p_rfc"] for t in table])
    dmse = np.array([t["d_mse"] for t in table])
    ok = np.array([np.isnan(p) or p >= 0.05 for p in pr])   # not degraded on r_FC

    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    ax[0].plot(lags, rho, "o-", color="#4C72B0")
    ax[0].plot(lags[ok], rho[ok], "o", ms=11, mfc="none", mec="#55A868", mew=2,
               label="FC fit not degraded")
    for L, r_, t_ in zip(lags, rho, taus):
        ax[0].annotate(rf"$\tau$={t_}", (L, r_), textcoords="offset points",
                       xytext=(6, -11), fontsize=8)
    ax[0].set_xlabel("lag (s)"); ax[0].set_ylabel(r"$\rho_{\rm brk}$")
    ax[0].set_title(r"(a)  reported quantity vs lag", fontsize=10); ax[0].legend(fontsize=8)

    ax[1].axhline(0, color="0.6", lw=0.8)
    ax[1].plot(lags, drfc, "o-", color="#C44E52", label=r"$\Delta r_{FC}$")
    ax[1].plot(lags[ok], drfc[ok], "o", ms=11, mfc="none", mec="#55A868", mew=2)
    ax[1].set_xlabel("lag (s)"); ax[1].set_ylabel(r"$\Delta r_{FC}$ vs $\tau$=%d" % REF_TAU)
    ax[1].set_title("(b)  FC fit quality (same target at every $\\tau$)", fontsize=10)

    ax[2].axhline(0, color="0.6", lw=0.8)
    ax[2].plot(lags, dmse, "s-", color="#8172B2")
    ax[2].set_xlabel("lag (s)"); ax[2].set_ylabel(r"$\Delta$ mse$_{FC}$ (%)")
    ax[2].set_title("(c)  second fit diagnostic", fontsize=10)

    fig.suptitle(f"Selection of the Ceff-fitting lag $\\tau$ — {TASK}, "
                 f"{table[-1]['n']} subjects, nstarts=10", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"tau_curve_{TASK}.{ext}", dpi=150, bbox_inches="tight",
                    facecolor="white")
    print(f"\nSaved {OUT/f'tau_curve_{TASK}.csv'} and tau_curve_{TASK}.png/.pdf")


if __name__ == "__main__":
    main()
