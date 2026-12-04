"""Decomposition of the directed block flux J~_ss into its sources (Supplementary Note on
flux sources; Appendix A of Figure_3_discussion.md, moved here 2026-11-15).

For each condition the per-subject Hopf fits are used to recompute the z-scored stationary
current J~_ss and its block average over the seven Yeo networks. Three variants are compared:
  full     : fitted coupling C and fitted frequencies (the reported quantity)
  symC     : symmetrised coupling (flux only from node heterogeneity of frequencies)
  hom      : homogeneous nodes (median a, omega, sigma; flux only from the asymmetry of C)
  symC+homW: both removed (should be ~0)

Usage
    python flux_decomposition.py [--max-subjects N]

Inputs (per-subject Hopf fits, not included in the repository; see README):
    <HCP root>/Hopf_params_subjects_dk62/Hopf_Params_Subjects_{REST1,SOCIAL}_...dk62.mat
    <WakeSleep root>/Hopf_params_subjects_WakeSleep/Hopf_Params_Subjects_{W,N3}_...dk62.mat
    dk62_labels_YEO7.csv in each root (the same file ships in neuro_HCP/ and neuro_WakeSleep/)
The roots default to neuro_HCP/ and neuro_WakeSleep/ of this repository and can be
overridden with the environment variables FDT_HCP_ROOT and FDT_WS_ROOT.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import scipy.io
from scipy.linalg import solve_continuous_lyapunov

REPO = Path(__file__).resolve().parents[2]          # repository root
sys.path.insert(0, str(REPO / "neuro_HCP" / "src"))  # package `fdt` (identical in both applications)
from fdt.ivfdt_metrics import construct_matrix_A     # noqa: E402
from fdt.yeo7 import get_yeo7_network_names, load_yeo7_mapping  # noqa: E402

NAMES = get_yeo7_network_names()
HCP_ROOT = Path(os.environ.get("FDT_HCP_ROOT", REPO / "neuro_HCP"))
WS_ROOT = Path(os.environ.get("FDT_WS_ROOT", REPO / "neuro_WakeSleep"))

# condition -> (root folder with dk62_labels_YEO7.csv, folder of the .mat fits, lag in TR)
cfg = {"REST1": (HCP_ROOT, "Hopf_params_subjects_dk62", 3),
       "SOCIAL": (HCP_ROOT, "Hopf_params_subjects_dk62", 3),
       "W": (WS_ROOT, "Hopf_params_subjects_WakeSleep", 1),
       "N3": (WS_ROOT, "Hopf_params_subjects_WakeSleep", 1)}


def fit_file(proj, hd, cond, tau):
    return proj / hd / (f"Hopf_Params_Subjects_{cond}_Ceffnorm_[1]_Tau_[{tau}]_Freqs_[subject]"
                        "_nstarts_[10]_loss_[mse_norm]_dk62.mat")


def load_condition(cond):
    """Per-subject parameters of one condition and the Yeo7 block index lists."""
    proj, hd, tau = cfg[cond]
    _, m, _ = load_yeo7_mapping(csv_path=proj / "dk62_labels_YEO7.csv")
    idx = [np.asarray(m[k], int) for k in sorted(m, key=float)]
    D = scipy.io.loadmat(str(fit_file(proj, hd, cond, tau)))
    return idx, D


def Jt(a, w, C, s):
    """z-scored x-block stationary current, same convention as 07_J_flux."""
    N = len(a)
    G = -construct_matrix_A(a, w, C, 1.0)
    Q = np.diag(np.r_[s, s] ** 2)
    V = solve_continuous_lyapunov(G, Q)
    J = 0.5 * (G @ V - V @ G.T)[:N, :N]
    d = np.sqrt(np.diag(V)[:N])
    return J / d[:, None] / d[None, :], np.diag(V)[:N]


def block(M, idx):
    K = len(idx)
    B = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            if i != j:
                B[i, j] = M[np.ix_(idx[i], idx[j])].mean()
    return B


def main(nmax=10**9):
    RES = {}
    for t in cfg:
        idx, D = load_condition(t)
        tau = cfg[t][2]
        a = D["a_sub"]
        fr = D["f_diff_sub"]
        C = D["Ceff_sub"]
        s = D["sigma_sub"]
        ns = min(a.shape[0], nmax)
        full, sym, hom, symw, netp = [], [], [], [], []
        for k in range(ns):
            w = 2 * np.pi * fr[k]
            Ck = C[k]
            N = len(a[k])
            one = np.ones(N)
            J, v = Jt(a[k], w, Ck, s[k])
            full.append(block(J, idx))
            Cs = 0.5 * (Ck + Ck.T)
            sym.append(block(Jt(a[k], w, Cs, s[k])[0], idx))
            hom.append(block(Jt(np.median(a[k]) * one, np.median(w) * one, Ck,
                                np.median(s[k]) * one)[0], idx))
            symw.append(block(Jt(a[k], np.median(w) * one, Cs, s[k])[0], idx))
            # C_ij = influence j -> i: column sum = out-strength, row sum = in-strength
            netp.append([[np.mean(x[i]) for i in idx]
                         for x in (a[k], fr[k], s[k], v, Ck.sum(0), Ck.sum(1))])
        full, sym, hom, symw = [np.median(x, 0) for x in (full, sym, hom, symw)]
        netp = np.median(netp, 0)
        ou = np.triu_indices(7, 1)

        def r(X):
            return np.corrcoef(full[ou], X[ou])[0, 1]

        print(f"\n===== {t}  (n={ns}, tau={tau})")
        print(f" |J| full={np.abs(full[ou]).mean():.2e} symC={np.abs(sym[ou]).mean():.2e} "
              f"homNodes={np.abs(hom[ou]).mean():.2e} symC+homW={np.abs(symw[ou]).mean():.2e}")
        print(f" corr with full: symC={r(sym):.2f}  homNodes={r(hom):.2f}  symC+homW={r(symw):.2f}")
        print(f" {'net':12s} {'out(full)':>9s} {'out(symC)':>9s} {'out(hom)':>9s} {'a':>7s} "
              f"{'f[Hz]':>7s} {'sigma':>7s} {'Vxx':>8s} {'Cout':>6s} {'Cin':>6s}")
        for i, n in enumerate(NAMES):
            print(f" {n:12s} {full[i].sum()/6:9.2e} {sym[i].sum()/6:9.2e} {hom[i].sum()/6:9.2e} "
                  + " ".join(f"{x:7.4f}" for x in netp[:, i]))
        RES[t] = dict(full=full, sym=sym, hom=hom, f=netp[1])

    ou = np.triu_indices(7, 1)
    ts = list(RES)
    for key in ("full", "hom", "sym"):
        print(f"\ncross-condition corr of block medians [{key}]")
        for i in range(4):
            print(f" {ts[i]:7s}" + " ".join(
                f"{np.corrcoef(RES[ts[i]][key][ou], RES[ts[j]][key][ou])[0, 1]:6.2f}"
                for j in range(4)))
    print("\nsymC part: corr(out-score, network f):")
    for t in ts:
        print(f" {t}: {np.corrcoef(RES[t]['sym'].sum(1), RES[t]['f'])[0, 1]:.2f}   "
              f"f range {RES[t]['f'].min():.4f}-{RES[t]['f'].max():.4f}")
    return RES


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-subjects", type=int, default=300,
                    help="subjects per condition (HCP is capped at 300 for speed; default 300)")
    args = ap.parse_args()
    main(args.max_subjects)
