"""
Figures and tables for the choice of the fitting lag (README_12_tau_sensitivity.md).

Produces (in output/):
  tau_sweep_empirical.{png,pdf,csv}   -- empirical COV_tau sweep: redundancy with FC,
                                          antisym fraction, antisym SNR vs a
                                          circular-shift null (README section 4, step 1)
  tau_replication.{png,pdf,csv}       -- the criterion applied to REST1 / WM /
                                          RELATIONAL at tau = 3, 5 (step 4)
  tau_redundancy_REST1_tau2.csv       -- COV_tau vs FC at the reference lag (step 5)
  tau_fit_convergence.csv             -- iterations and group loss of the candidate fits (step 5)

Everything is computed from the fits, logs and preprocessed time series;
nothing is typed in by hand.

Usage:
    python make_tau_figures.py            # everything
    python make_tau_figures.py sweep
    python make_tau_figures.py replication
    python make_tau_figures.py tables     # redundancy + convergence tables only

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
import pandas as pd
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

GCONST, TR, NPARC = 1.0, 0.72, 62
FIT_TAG = "nstarts_[10]_loss_[mse_norm]"
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
TASKS = ["REST1", "WM", "RELATIONAL"]
COL = {"REST1": "#4C72B0", "WM": "#DD8452", "RELATIONAL": "#55A868"}


# --------------------------------------------------------------------------- #
# section 2 : empirical sweep straight off the preprocessed time series
# --------------------------------------------------------------------------- #
def fig_sweep(task="REST1", nsub=60, taus=(1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20)):
    ts_file = (PROJECT / "00_HCP_TS_and_Hopf_parameters" / "1_Freqs_Python_HCP_dk62"
               / f"TS_prepro_{task}_dk62.mat")
    TS = np.asarray(scipy.io.loadmat(str(ts_file))["ts_task_prepro"])[:nsub]
    off = ~np.eye(NPARC, dtype=bool)

    def covtau(t2, tau):
        T = t2.shape[0]
        mu = t2.mean(0)
        C0 = np.cov(t2, rowvar=False)
        sd = np.sqrt(np.maximum(np.diag(C0), 0))
        den = np.outer(sd, sd)
        M = C0 if tau == 0 else ((t2[tau:] - mu).T @ (t2[:T - tau] - mu)) / T
        f = lambda X: np.divide(X, den, out=np.zeros_like(X), where=den > 0)
        return f(M), f(C0)

    rows = []
    for tau in taus:
        rr, ratio, mag, floor = [], [], [], []
        for s in range(TS.shape[0]):
            t2 = TS[s][:, 9:-10].T
            M, FC = covtau(t2, tau)
            S, A = (M + M.T) / 2, (M - M.T) / 2
            rr.append(np.corrcoef(M[off], FC[off])[0, 1])
            ratio.append(np.linalg.norm(A) / np.linalg.norm(S))
            mag.append(np.linalg.norm(A))
            rng = np.random.default_rng(s)
            t2s = np.column_stack([np.roll(t2[:, p], rng.integers(50, t2.shape[0] - 50))
                                   for p in range(NPARC)])
            Ms, _ = covtau(t2s, tau)
            floor.append(np.linalg.norm((Ms - Ms.T) / 2))
        rows.append((tau, np.mean(rr), np.mean(ratio), np.mean(mag), np.mean(floor)))
        print(f"  tau={tau:>3}  corr(FC,COVtau)={np.mean(rr):+.4f}  "
              f"|A|/|S|={np.mean(ratio):.4f}  SNR={np.mean(mag)/np.mean(floor):.3f}")

    R = np.array(rows)
    lag = R[:, 0] * TR
    pd.DataFrame({"tau": R[:, 0].astype(int), "lag_s": lag, "corr_FC_COVtau": R[:, 1],
                  "antisym_frac_A_over_S": R[:, 2], "antisym_norm": R[:, 3],
                  "antisym_norm_shift_null": R[:, 4], "antisym_SNR": R[:, 3] / R[:, 4],
                  "n_subjects": TS.shape[0]}).to_csv(OUT / "tau_sweep_empirical.csv", index=False)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    ax[0].axhline(0, color="0.7", lw=0.8)
    ax[0].plot(lag, R[:, 1], "o-", color="#4C72B0")
    ax[0].set_ylabel(r"corr(FC, COV$_\tau$)"); ax[0].set_title("(a)  redundancy with FC", fontsize=10)
    ax[1].plot(lag, R[:, 2], "o-", color="#C44E52")
    ax[1].set_ylabel(r"$\|A\|/\|S\|$"); ax[1].set_title("(b)  antisymmetric fraction", fontsize=10)
    ax[2].axhline(1.0, color="0.7", lw=0.8, ls="--")
    ax[2].plot(lag, R[:, 3] / R[:, 4], "o-", color="#55A868")
    ax[2].set_ylabel("antisym SNR"); ax[2].set_title("(c)  signal vs circular-shift null", fontsize=10)
    for a in ax:
        a.set_xlabel("lag (s)")
        for t_ in (2, 3, 5):
            a.axvline(t_ * TR, color="0.85", lw=0.8, zorder=0)
    fig.suptitle(f"Empirical COV$_\\tau$ sweep — {task}, {nsub} subjects "
                 f"(grey lines: $\\tau$ = 2, 3, 5)", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"tau_sweep_empirical.{ext}", dpi=150,
                    bbox_inches="tight", facecolor="white")
    print(f"  saved {OUT/'tau_sweep_empirical.png'}")


# --------------------------------------------------------------------------- #
# section 5b.6 : criterion applied across tasks
# --------------------------------------------------------------------------- #
def skew_sym(a, sg, om, C):
    Q = np.diag(np.concatenate([sg, sg]) ** 2)
    node = compute_all_nodes(-construct_matrix_A(a, om, C, GCONST), Q,
                             block="x", check_stability=True)
    g = global_iv_fdt_metrics(node["I_inf_var"], block="x", I_inf_raw=node["I_inf"])
    return g["I_skew_RMS"], g["I_sym_RMS"]


def fig_replication(taus=(3, 5)):
    iu, ju = np.triu_indices(NPARC, k=1)
    data = {}
    for task in TASKS:
        ref = scipy.io.loadmat(str(
            PROJECT / "Hopf_params_subjects_dk62"
            / f"Hopf_Params_Subjects_{task}_Ceffnorm_[1]_Tau_[2]_Freqs_[subject]_{FIT_TAG}_dk62.mat"))
        pts = []
        for tau in taus:
            R = []
            for f in sorted(glob.glob(str(HERE / "code" /
                    f"Hopf_Params_Sub_*_{task}_Ceffnorm_[[]1[]]_Tau_[[]{tau}[]]_*.mat"))):
                sid = int(re.search(r"Sub_(\d+)", Path(f).name).group(1)) - 1
                d = scipy.io.loadmat(f)
                g = lambda k: (np.asarray(d[k], float)[0]
                               if np.asarray(d[k]).ndim == 3 else np.asarray(d[k], float))
                try:
                    skN, syN = skew_sym(np.asarray(d["a_sub"], float).squeeze(),
                                        np.asarray(d["sigma_sub"], float).squeeze(),
                                        2 * np.pi * np.asarray(d["f_diff_sub"], float).squeeze(),
                                        g("Ceff_sub"))
                    sk2, sy2 = skew_sym(np.asarray(ref["a_sub"][sid], float).squeeze(),
                                        np.asarray(ref["sigma_sub"][sid], float).squeeze(),
                                        2 * np.pi * np.asarray(ref["f_diff_sub"][sid], float).squeeze(),
                                        np.asarray(ref["Ceff_sub"][sid], float))
                except Exception:
                    continue
                FCe, FCs = g("FCemp_sub"), g("FCsim_sub")
                FCe2 = np.asarray(ref["FCemp_sub"][sid], float)
                FCs2 = np.asarray(ref["FCsim_sub"][sid], float)
                R.append((skN / (skN + syN), sk2 / (sk2 + sy2),
                          np.corrcoef(FCe[iu, ju], FCs[iu, ju])[0, 1],
                          np.corrcoef(FCe2[iu, ju], FCs2[iu, ju])[0, 1],
                          np.mean((FCe[iu, ju] - FCs[iu, ju]) ** 2),
                          np.mean((FCe2[iu, ju] - FCs2[iu, ju]) ** 2)))
            R = np.array(R)
            if not len(R):
                continue
            dr = (R[:, 2] - R[:, 3]).mean()
            p = stats.ttest_rel(R[:, 2], R[:, 3]).pvalue
            dm = 100 * (R[:, 4].mean() - R[:, 5].mean()) / R[:, 5].mean()
            pts.append(dict(tau=tau, rho=R[:, 0].mean(), rho0=R[:, 1].mean(),
                            drho=100 * (R[:, 0].mean() - R[:, 1].mean()) / R[:, 1].mean(),
                            dr=dr, p=p, dm=dm,
                            degraded=(p < 0.05 and dr < 0 and dm > 0), n_subjects=len(R)))
        data[task] = pts
        print(f"  {task}: " + "  ".join(
            f"tau={q['tau']} drho={q['drho']:+.1f}% dr={q['dr']:+.4f} "
            f"p={q['p']:.1e} dmse={q['dm']:+.2f}% {'DEGRADED' if q['degraded'] else 'ok'}"
            for q in pts))

    pd.DataFrame([dict(task=t, tau_ref=2, **q) for t, pts in data.items() for q in pts]).rename(
        columns={"rho": "rho_brk", "rho0": "rho_brk_ref", "drho": "d_rho_pct", "dr": "d_r_FC",
                 "p": "p_r_FC", "dm": "d_mse_FC_pct"}).to_csv(OUT / "tau_replication.csv", index=False)

    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for task, pts in data.items():
        c = COL[task]
        lags = [2 * TR] + [q["tau"] * TR for q in pts]
        rho = [pts[0]["rho0"]] + [q["rho"] for q in pts]
        ax[0].plot(lags, rho, "o-", color=c, label=task)
        ax[1].plot([q["tau"] * TR for q in pts], [q["dr"] for q in pts], "o-", color=c, label=task)
        ax[2].plot([q["tau"] * TR for q in pts], [q["dm"] for q in pts], "s-", color=c, label=task)
        for q in pts:
            if q["degraded"]:
                ax[1].plot(q["tau"] * TR, q["dr"], "x", ms=13, mew=2.5, color="k")
                ax[2].plot(q["tau"] * TR, q["dm"], "x", ms=13, mew=2.5, color="k")
    ax[0].set_ylabel(r"$\rho_{\rm brk}$"); ax[0].set_title("(a)  reported quantity", fontsize=10)
    ax[1].axhline(0, color="0.7", lw=0.8)
    ax[1].set_ylabel(r"$\Delta r_{FC}$ vs $\tau$=2"); ax[1].set_title("(b)  FC fit — diagnostic 1", fontsize=10)
    ax[2].axhline(0, color="0.7", lw=0.8)
    ax[2].set_ylabel(r"$\Delta$ mse$_{FC}$ (%)"); ax[2].set_title("(c)  FC fit — diagnostic 2", fontsize=10)
    for a in ax:
        a.set_xlabel("lag (s)"); a.legend(fontsize=8)
    fig.suptitle("Criterion applied across tasks — 200 subjects each, nstarts=10.  "
                 "$\\times$ = degraded (both diagnostics)", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"tau_replication.{ext}", dpi=150,
                    bbox_inches="tight", facecolor="white")
    print(f"  saved {OUT/'tau_replication.png'}")


# --------------------------------------------------------------------------- #
# section 1 : redundancy of COV_tau with FC at the reference lag
# --------------------------------------------------------------------------- #
def table_redundancy(task="REST1", tau=2):
    """Group-mean empirical FC and COV_tau from the production fit at `tau`,
    off-diagonal entries: correlation, linear fit COV_tau ~ a FC + b, the
    residual's size and its antisymmetric share."""
    d = scipy.io.loadmat(str(
        PROJECT / "Hopf_params_subjects_dk62"
        / f"Hopf_Params_Subjects_{task}_Ceffnorm_[1]_Tau_[{tau}]_Freqs_[subject]_{FIT_TAG}_dk62.mat"),
        variable_names=["FCemp_sub", "COVtauemp_sub"])
    FC, M = d["FCemp_sub"].mean(0), d["COVtauemp_sub"].mean(0)
    off = ~np.eye(NPARC, dtype=bool)
    a, b = np.polyfit(FC[off], M[off], 1)
    R = np.where(off, M - (a * FC + b), 0.0)
    S, A = (M + M.T) / 2, (M - M.T) / 2
    row = dict(task=task, tau=tau, lag_s=tau * TR, n_subjects=d["FCemp_sub"].shape[0],
               corr_FC_COVtau_offdiag=np.corrcoef(FC[off], M[off])[0, 1], fit_a=a, fit_b=b,
               resid_norm_over_COVtau_norm_offdiag=np.linalg.norm(R) / np.linalg.norm(M[off]),
               resid_antisym_norm_share=np.linalg.norm((R - R.T) / 2) / np.linalg.norm(R),
               norm_S_COVtau=np.linalg.norm(S), norm_A_COVtau=np.linalg.norm(A),
               norm_FC=np.linalg.norm(FC))
    pd.DataFrame([row]).to_csv(OUT / f"tau_redundancy_{task}_tau{tau}.csv", index=False)
    print("  " + "  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))


# --------------------------------------------------------------------------- #
# convergence of the candidate fits (per-subject logs, group files)
# --------------------------------------------------------------------------- #
def table_convergence():
    """Optimizer iterations per subject (summed over restarts, from the fit
    logs) and the group fit's final loss, per task and candidate tau."""
    rows = []
    for f in sorted(glob.glob(str(HERE / "code" / "Hopf_Params_Group_*_Tau_*.mat"))):
        m = re.search(r"Group_(\w+?)_Ceffnorm_\[1\]_Tau_\[(\d+)\]", Path(f).name)
        task, tau = m.group(1), int(m.group(2))
        err = np.asarray(scipy.io.loadmat(f)["error_iter_group"], float).ravel()
        its = []
        for lg in glob.glob(str(HERE / "code" / "logs" /
                f"Hopf_Params_Sub_*_{task}_Ceffnorm_[[]1[]]_Tau_[[]{tau}[]]_*.log")):
            runs = re.split(r"\[Multi-start\] Run \d+/\d+: final_loss", open(lg).read())[:-1]
            its.append(sum(int(re.findall(r"Iter\s+(\d+)/", r)[-1]) for r in runs
                           if re.findall(r"Iter\s+(\d+)/", r)))
        rows.append(dict(task=task, tau=tau, n_subject_logs=len(its),
                         iterations_per_subject_median=float(np.median(its)) if its else np.nan,
                         iterations_total=int(np.sum(its)) if its else 0,
                         group_final_loss=float(err[np.isfinite(err)][-1])))
    pd.DataFrame(rows).sort_values(["task", "tau"]).to_csv(OUT / "tau_fit_convergence.csv", index=False)
    print(pd.DataFrame(rows).sort_values(["task", "tau"]).to_string(index=False))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("both", "sweep"):
        print("section 2 — empirical sweep:"); fig_sweep()
    if which in ("both", "replication"):
        print("section 5b.6 — cross-task replication:"); fig_replication()
    if which in ("both", "tables"):
        print("section 1 — redundancy at the reference lag:"); table_redundancy()
        print("candidate-fit convergence:"); table_convergence()
