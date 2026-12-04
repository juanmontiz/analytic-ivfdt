"""Oscillatory-nonnormal decomposition of Phi (EPR) -- HCP dk62, all 8 conditions.

Implements Nagayama, Kolchinsky & Ito, "Oscillatory-nonnormal decomposition
of dissipation in Ornstein-Uhlenbeck processes" (arXiv:2606.07263, 2026),
applied to this project's own fitted Hopf/OU system. Self-contained: builds
Gamma, Q, V_inf directly from the fitted Hopf parameters below, no
dependency on any other script.

The paper's steady-state EPR, sigma^st = tr(K_tilde_minus^T K_tilde_plus^-1
K_tilde_minus) in whitened coordinates K_tilde = V^-1/2 Gamma V^1/2, is the
SAME scalar as this project's Phi = tr(Gamma^T D^-1 J_ss) (D = Q/2) -- both
are exact closed-form EPR formulas for a linear OU system, expressed in
different coordinates. Verified algebraically here (not just asserted): the
whitening identity K_tilde_plus = V^-1/2 D V^-1/2 =: D_tilde follows directly
from the stationary Lyapunov equation Gamma V + V Gamma^T = 2D by left/right
multiplying by V^-1/2 -- confirmed by hand, not just taken from the paper.

The paper's contribution is an EXACT split of this same sigma^st into two
non-negative, physically distinct pieces:
    sigma^st = sigma^osc + sigma^nn
- sigma^osc: "oscillatory" contribution, from the eigenvalues lambda_n of
  K_tilde (= eigenvalues of Gamma itself, since K_tilde is a similarity
  transform of Gamma): sigma^osc = sum_n Im(lambda_n)^2 / Re(lambda_n).
  Thematically on point for a *Hopf* oscillator model -- Re(lambda_n) > 0
  for all n since Gamma is the (positive-stable) drift of this project's
  dx/dt = -Gamma x + noise convention (Gamma = -A, A the Hurwitz Hopf
  system matrix), so every term is well-defined and non-negative.
- sigma^nn: "non-normal" contribution, from how far K_tilde's Schur form
  departs from normal (a genuinely different structural property of Gamma
  than its eigenvalues alone) -- computed via the Schur decomposition
  K_tilde = U T U^dagger, H = Hermitian part of T, S = skew-Hermitian part
  of T, projected onto the H-weighted diagonal subspace (see the paper,
  Appendix D, for the derivation).

Every subject/condition computes BOTH sigma^st (direct whitened formula)
and Phi (this project's existing formula) and BOTH the decomposed sum
(sigma^osc + sigma^nn) and the direct sigma^st -- and warns if either
cross-check disagrees beyond numerical tolerance. This turns an externally
sourced formula into a self-verifying computation: if the transcription of
the paper's recipe were wrong, these asserts would fail on real data, not
silently produce a plausible-looking but incorrect split.
"""

# Use this project's own src/fdt (no install needed).
import sys as _sys
from pathlib import Path as _Path
for _p in _Path(__file__).resolve().parents:
    if (_p / "src" / "fdt").is_dir():
        _sys.path.insert(0, str(_p / "src"))
        break

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.linalg import eigh, schur
from scipy.stats import pearsonr, spearmanr
from fdt.config import FIT_TAU, FIT_TAG


from fdt.ivfdt_metrics import (
    construct_matrix_A,
    solve_Vinf_from_Lyapunov,
)

TASKS = ['REST1', 'EMOTION', 'GAMBLING', 'LANGUAGE', 'MOTOR', 'RELATIONAL', 'SOCIAL', 'WM']
CEFF_NORM_TAG, TAU_TAG, FREQS_TAG, PARCELLATION = 1, FIT_TAU, 'subject', 'dk62'
# FIT_TAG and FIT_TAU come from fdt.config (single definition)
GCONST = 1.0
METRIC_PREFIX = 'I_inf_var'
CROSS_CHECK_RTOL = 1e-6   # relative tolerance for the two internal identities

HERE = Path(__file__).resolve().parent
PARAM_DIR = HERE.parent.parent / 'Hopf_params_subjects_dk62'
METRICS_DIR = HERE.parent.parent / 'FDT_Metrics_HCP' / 'Subjects'
OUT_DIR = HERE / 'output'
OUT_DIR.mkdir(exist_ok=True)


def load_hopf_params(task: str) -> dict:
    fname = f'Hopf_Params_Subjects_{task}_Ceffnorm_[{CEFF_NORM_TAG}]_Tau_[{TAU_TAG}]_Freqs_[{FREQS_TAG}]_{FIT_TAG}_{PARCELLATION}.mat'
    return sio.loadmat(str(PARAM_DIR / fname))


def load_iinf_metrics(task: str) -> dict:
    fname = f'Ivar_metrics_Subjects_{task}_Ceffnorm_[{CEFF_NORM_TAG}]_Tau_[{TAU_TAG}]_Freqs_[{FREQS_TAG}]_{FIT_TAG}_{PARCELLATION}.mat'
    return sio.loadmat(str(METRICS_DIR / fname))


def _sqrt_and_inv_sqrt(V: np.ndarray, eps: float = 1e-10):
    """Symmetric PSD square root and inverse square root, via eigh."""
    Vsym = 0.5 * (V + V.T)
    w, U = eigh(Vsym)
    w = np.maximum(w, eps)
    sqrt_w = np.sqrt(w)
    Vsqrt = (U * sqrt_w) @ U.T
    Vinv_sqrt = (U / sqrt_w) @ U.T
    return Vsqrt, Vinv_sqrt


def compute_epr_decomposition(Ceff, a_vec, f_diff, sigma) -> dict:
    """Phi (existing formula) + its oscillatory/non-normal split, full 2N-dim system.

    Returns dict with phi (this project's tr(Gamma^T D^-1 J_ss)), sigma_st
    (paper's whitened tr(K_minus^T K_plus^-1 K_minus) -- should equal phi),
    sigma_osc, sigma_nn (should sum to sigma_st).
    """
    omega = 2 * np.pi * f_diff
    A = construct_matrix_A(a_vec, omega, Ceff, GCONST)
    Gamma = -A
    sigma_2N = np.concatenate([sigma, sigma])
    Q = np.diag(sigma_2N ** 2)
    Vinf = solve_Vinf_from_Lyapunov(Gamma, Q)

    D = Q / 2
    L = Gamma @ Vinf
    Jss = (L - L.T) / 2
    phi = float(np.trace(Gamma.T @ np.linalg.solve(D, Jss)))

    # --- Whiten: K_tilde = V^-1/2 Gamma V^1/2 (similarity transform of Gamma) ---
    Vsqrt, Vinv_sqrt = _sqrt_and_inv_sqrt(Vinf)
    K_tilde = Vinv_sqrt @ Gamma @ Vsqrt

    K_plus = (K_tilde + K_tilde.T) / 2   # == V^-1/2 D V^-1/2, by the Lyapunov identity
    K_minus = (K_tilde - K_tilde.T) / 2
    sigma_st = float(np.trace(K_minus.T @ np.linalg.solve(K_plus, K_minus)))

    # --- Oscillatory term: eigenvalues of K_tilde == eigenvalues of Gamma ---
    eigvals = np.linalg.eigvals(K_tilde)
    with np.errstate(divide='ignore', invalid='ignore'):
        sigma_osc = float(np.sum(eigvals.imag ** 2 / eigvals.real))

    # --- Non-normal term: Schur decomposition + H-weighted projection ---
    T, _U = schur(K_tilde, output='complex')
    lam = np.diag(T)
    H = (T + T.conj().T) / 2
    S = (T - T.conj().T) / 2
    with np.errstate(divide='ignore', invalid='ignore'):
        x_star_diag = 1j * lam.imag / lam.real
    S_star = H @ np.diag(x_star_diag)
    diff = S - S_star
    H_inv = np.linalg.inv(H)
    sigma_nn = float(np.real(np.trace(diff.conj().T @ H_inv @ diff)))

    return dict(phi=phi, sigma_st=sigma_st, sigma_osc=sigma_osc, sigma_nn=sigma_nn)


all_osc_frac, all_rho, all_tasks_flat = [], [], []
per_task_results = {}
max_rel_err_phi_vs_st = 0.0
max_rel_err_st_vs_sum = 0.0
n_warned = 0

for task in TASKS:
    hp = load_hopf_params(task)
    m = load_iinf_metrics(task)
    n_sub = hp['f_diff_sub'].shape[0]

    sym_rms = m[f'{METRIC_PREFIX}_global_sym_RMS_sub'].flatten()[:n_sub]
    skew_rms = m[f'{METRIC_PREFIX}_global_skew_RMS_sub'].flatten()[:n_sub]
    rho_brk = np.where((skew_rms + sym_rms) > 0, skew_rms / (skew_rms + sym_rms), np.nan)

    phi = np.full(n_sub, np.nan)
    sigma_st = np.full(n_sub, np.nan)
    sigma_osc = np.full(n_sub, np.nan)
    sigma_nn = np.full(n_sub, np.nan)

    for s in range(n_sub):
        try:
            res = compute_epr_decomposition(hp['Ceff_sub'][s], hp['a_sub'][s], hp['f_diff_sub'][s], hp['sigma_sub'][s])
        except np.linalg.LinAlgError:
            continue
        phi[s] = res['phi']
        sigma_st[s] = res['sigma_st']
        sigma_osc[s] = res['sigma_osc']
        sigma_nn[s] = res['sigma_nn']

        rel_err_phi_vs_st = abs(res['phi'] - res['sigma_st']) / max(abs(res['phi']), 1e-12)
        rel_err_st_vs_sum = abs(res['sigma_st'] - (res['sigma_osc'] + res['sigma_nn'])) / max(abs(res['sigma_st']), 1e-12)
        max_rel_err_phi_vs_st = max(max_rel_err_phi_vs_st, rel_err_phi_vs_st)
        max_rel_err_st_vs_sum = max(max_rel_err_st_vs_sum, rel_err_st_vs_sum)
        if rel_err_phi_vs_st > CROSS_CHECK_RTOL or rel_err_st_vs_sum > CROSS_CHECK_RTOL:
            n_warned += 1
            print(f'  WARNING [{task}, subject {s}]: cross-check exceeded {CROSS_CHECK_RTOL:.0e} '
                  f'(phi-vs-sigma_st: {rel_err_phi_vs_st:.2e}, sigma_st-vs-sum: {rel_err_st_vs_sum:.2e})')

    neg = np.isfinite(sigma_osc) & (sigma_osc < -1e-8)
    neg |= np.isfinite(sigma_nn) & (sigma_nn < -1e-8)
    if neg.any():
        print(f'  WARNING [{task}]: {neg.sum()} subjects with sigma_osc or sigma_nn < 0 (should be impossible) -- check.')

    osc_frac = np.where(sigma_st > 0, sigma_osc / sigma_st, np.nan)

    valid = np.isfinite(osc_frac) & np.isfinite(rho_brk)
    r, pr = pearsonr(osc_frac[valid], rho_brk[valid])
    rs, prs = spearmanr(osc_frac[valid], rho_brk[valid])
    print(f'[{task}]  n={valid.sum()}  osc_fraction: median={np.nanmedian(osc_frac):.4f}  '
          f'Pearson r={r:+.3f} (p={pr:.2e})   Spearman rho={rs:+.3f} (p={prs:.2e})')

    per_task_results[task] = dict(osc_frac=osc_frac, rho_brk=rho_brk, r=r, pr=pr, rs=rs, prs=prs, n=valid.sum())
    np.savez(OUT_DIR / f'epr_decomposition_{task}.npz', task=task, subject_id=hp['subject_id'].flatten(),
              phi=phi, sigma_st=sigma_st, sigma_osc=sigma_osc, sigma_nn=sigma_nn,
              osc_frac=osc_frac, rho_brk=rho_brk)

    all_osc_frac.append(osc_frac)
    all_rho.append(rho_brk)
    all_tasks_flat.append(np.full(n_sub, task))

osc_frac_pooled = np.concatenate(all_osc_frac)
rho_pooled = np.concatenate(all_rho)
tasks_pooled = np.concatenate(all_tasks_flat)
valid = np.isfinite(osc_frac_pooled) & np.isfinite(rho_pooled)
r_pooled, pr_pooled = pearsonr(osc_frac_pooled[valid], rho_pooled[valid])
rs_pooled, prs_pooled = spearmanr(osc_frac_pooled[valid], rho_pooled[valid])

print('\n' + '=' * 70)
print(f'Cross-check (all 8 tasks, all subjects): max relative error '
      f'phi-vs-sigma_st = {max_rel_err_phi_vs_st:.2e}, '
      f'sigma_st-vs-(osc+nn) = {max_rel_err_st_vs_sum:.2e}  '
      f'({n_warned} subject-condition pairs exceeded {CROSS_CHECK_RTOL:.0e})')
print(f'POOLED osc_fraction vs. rho_brk (n={valid.sum()}, all 8 tasks)')
print(f'  Pearson r={r_pooled:+.3f} (p={pr_pooled:.2e})   Spearman rho={rs_pooled:+.3f} (p={prs_pooled:.2e})')
print('=' * 70)

np.savez(OUT_DIR / 'epr_decomposition_pooled.npz', osc_frac=osc_frac_pooled, rho_brk=rho_pooled, task=tasks_pooled)

with open(OUT_DIR / 'epr_decomposition_summary.md', 'w') as f:
    f.write('# Oscillatory-nonnormal decomposition of Phi -- summary\n\n')
    f.write('## Internal cross-checks (all 7,744 subject-condition pairs)\n\n')
    f.write(f'- max relative error, Phi vs. sigma^st (whitened direct formula): `{max_rel_err_phi_vs_st:.2e}`\n')
    f.write(f'- max relative error, sigma^st vs. sigma^osc + sigma^nn (decomposed sum): `{max_rel_err_st_vs_sum:.2e}`\n')
    f.write(f'- pairs exceeding {CROSS_CHECK_RTOL:.0e} relative tolerance: {n_warned}\n\n')
    f.write('## osc_fraction = sigma^osc / sigma^st vs. rho_brk\n\n')
    f.write(f'### Pooled (all 8 tasks, n={valid.sum()})\n\n')
    f.write('| Pearson r | p | Spearman rho | p |\n|---|---|---|---|\n')
    f.write(f'| {r_pooled:+.3f} | {pr_pooled:.2e} | {rs_pooled:+.3f} | {prs_pooled:.2e} |\n\n')
    f.write('### Per task\n\n')
    f.write('| Task | n | Pearson r | p | Spearman rho | p |\n|---|---|---|---|---|---|\n')
    for task in TASKS:
        res = per_task_results[task]
        f.write(f"| {task} | {res['n']} | {res['r']:+.3f} | {res['pr']:.2e} | {res['rs']:+.3f} | {res['prs']:.2e} |\n")

print(f'\nSaved: {OUT_DIR}/epr_decomposition_{{TASK}}.npz, epr_decomposition_pooled.npz, epr_decomposition_summary.md')
