"""Oscillatory/non-normal Phi decomposition vs. global IV-FDT magnitude metrics -- HCP dk62.

Does the *oscillatory* vs. *non-normal* split of the entropy production
rate Phi (Nagayama, Kolchinsky & Ito 2026, arXiv:2606.07263 -- see
../epr_decomposition/README_EPR_Decomposition.md for the full derivation,
duplicated here for self-containment) track the global IV-FDT magnitude
metrics I_tot_RMS, I_skew_RMS and I_self_RMS, computed independently by
04_compute_metrics on the variance-normalised matrix?

Category note: osc_frac is a FRACTION (like rho_brk); the three I_*_RMS
targets are MAGNITUDES. ../epr_decomposition/ already tested
fraction-vs-fraction (osc_frac vs. rho_brk); this folder deliberately
tests fraction-vs-magnitude instead, as a follow-up -- and, since the
ratio's two raw ingredients (sigma_osc, sigma_nn) are computed anyway,
also tests each of THOSE against the same three magnitude targets, so a
strong osc_frac result can be traced to "the ratio" vs. "one raw
component alone."

Primary (decomposition side): osc_frac = sigma_osc / sigma_st, plus
sigma_osc and sigma_nn individually (9 primary-x-target combinations
total).

Targets (magnitude side, all variance-normalised, loaded not recomputed):
- I_tot_RMS: total magnitude (mixes symmetric and antisymmetric structure).
- I_skew_RMS: antisymmetric-only magnitude -- most directly comparable in
  spirit to sigma_osc/sigma_nn, both being about directional structure.
- I_self_RMS: symmetric-only magnitude -- a specificity control, same role
  as in this project's other comparisons (broken_detailed_balance,
  insideout_vs_analytical).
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

TARGET_LABELS = {'I_tot_RMS': 'I_tot_RMS', 'I_skew_RMS': 'I_skew_RMS', 'I_self_RMS': 'I_self_RMS'}
PRIMARY_LABELS = {'osc_frac': 'osc_frac', 'sigma_osc': 'sigma_osc', 'sigma_nn': 'sigma_nn'}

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


def _sqrt_and_inv_sqrt(V, eps=1e-10):
    Vsym = 0.5 * (V + V.T)
    w, U = eigh(Vsym)
    w = np.maximum(w, eps)
    sqrt_w = np.sqrt(w)
    return (U * sqrt_w) @ U.T, (U / sqrt_w) @ U.T


def compute_osc_nn(Ceff, a_vec, f_diff, sigma):
    """sigma_osc, sigma_nn, sigma_st (=osc+nn=Phi) -- duplicated from
    ../epr_decomposition/compute_epr_decomposition.py for self-containment
    (see that file/README for the full derivation and cross-checks)."""
    omega = 2 * np.pi * f_diff
    A = construct_matrix_A(a_vec, omega, Ceff, GCONST)
    Gamma = -A
    sigma_2N = np.concatenate([sigma, sigma])
    Q = np.diag(sigma_2N ** 2)
    Vinf = solve_Vinf_from_Lyapunov(Gamma, Q)

    Vsqrt, Vinv_sqrt = _sqrt_and_inv_sqrt(Vinf)
    K_tilde = Vinv_sqrt @ Gamma @ Vsqrt
    K_plus = (K_tilde + K_tilde.T) / 2
    K_minus = (K_tilde - K_tilde.T) / 2
    sigma_st = float(np.trace(K_minus.T @ np.linalg.solve(K_plus, K_minus)))

    eigvals = np.linalg.eigvals(K_tilde)
    with np.errstate(divide='ignore', invalid='ignore'):
        sigma_osc = float(np.sum(eigvals.imag ** 2 / eigvals.real))

    T, _U = schur(K_tilde, output='complex')
    lam = np.diag(T)
    H = (T + T.conj().T) / 2
    S = (T - T.conj().T) / 2
    with np.errstate(divide='ignore', invalid='ignore'):
        x_star_diag = 1j * lam.imag / lam.real
    S_star = H @ np.diag(x_star_diag)
    diff = S - S_star
    sigma_nn = float(np.real(np.trace(diff.conj().T @ np.linalg.inv(H) @ diff)))

    return sigma_osc, sigma_nn, sigma_st


all_primaries = {k: [] for k in PRIMARY_LABELS}
all_targets = {k: [] for k in TARGET_LABELS}
all_tasks_flat = []
per_task_results = {}  # per_task_results[task][primary][target] = stats dict

for task in TASKS:
    hp = load_hopf_params(task)
    m = load_iinf_metrics(task)

    hp_id = hp['subject_id'].flatten()
    metrics_id = m['subject_id'].flatten()
    n_sub = min(len(hp_id), len(metrics_id))
    assert np.array_equal(hp_id[:n_sub], metrics_id[:n_sub]), (
        f'[{task}] subject ordering mismatch between Hopf params and Ivar_metrics.'
    )

    tot_rms = m[f'{METRIC_PREFIX}_global_tot_RMS_sub'].flatten()[:n_sub]
    skew_rms = m[f'{METRIC_PREFIX}_global_skew_RMS_sub'].flatten()[:n_sub]
    self_rms = m[f'{METRIC_PREFIX}_global_self_RMS_sub'].flatten()[:n_sub]

    sigma_osc = np.full(n_sub, np.nan)
    sigma_nn = np.full(n_sub, np.nan)
    sigma_st = np.full(n_sub, np.nan)

    for s in range(n_sub):
        try:
            sigma_osc[s], sigma_nn[s], sigma_st[s] = compute_osc_nn(
                hp['Ceff_sub'][s], hp['a_sub'][s], hp['f_diff_sub'][s], hp['sigma_sub'][s])
        except np.linalg.LinAlgError:
            continue

    osc_frac = np.where(sigma_st > 0, sigma_osc / sigma_st, np.nan)
    primaries = {'osc_frac': osc_frac, 'sigma_osc': sigma_osc, 'sigma_nn': sigma_nn}
    targets = {'I_tot_RMS': tot_rms, 'I_skew_RMS': skew_rms, 'I_self_RMS': self_rms}

    print(f'[{task}]  n={n_sub}  osc_frac: median={np.nanmedian(osc_frac):.4f}')
    task_stats = {}
    for pname, plabel in PRIMARY_LABELS.items():
        primary = primaries[pname]
        task_stats[pname] = {}
        for name, label in TARGET_LABELS.items():
            target = targets[name]
            valid = np.isfinite(primary) & np.isfinite(target)
            r, pr = pearsonr(primary[valid], target[valid])
            rs, prs = spearmanr(primary[valid], target[valid])
            print(f'    {plabel:<10} vs. {label:<12} n={valid.sum():<5} Pearson r={r:+.3f} (p={pr:.2e})   Spearman rho={rs:+.3f} (p={prs:.2e})')
            task_stats[pname][name] = dict(r=r, pr=pr, rs=rs, prs=prs, n=int(valid.sum()))

    per_task_results[task] = task_stats
    np.savez(OUT_DIR / f'decomposition_vs_global_{task}.npz', task=task, subject_id=hp_id[:n_sub],
              sigma_osc=sigma_osc, sigma_nn=sigma_nn, sigma_st=sigma_st, osc_frac=osc_frac,
              I_tot_RMS=tot_rms, I_skew_RMS=skew_rms, I_self_RMS=self_rms)

    for name in PRIMARY_LABELS:
        all_primaries[name].append(primaries[name])
    for name in TARGET_LABELS:
        all_targets[name].append(targets[name])
    all_tasks_flat.append(np.full(n_sub, task))

tasks_pooled = np.concatenate(all_tasks_flat)
pooled_stats = {}  # pooled_stats[primary][target] = stats dict

print('\n' + '=' * 70)
print(f'POOLED (n={len(tasks_pooled)}, all 8 tasks)')
save_kwargs = {'task': tasks_pooled}
primaries_pooled = {}
for pname in PRIMARY_LABELS:
    primaries_pooled[pname] = np.concatenate(all_primaries[pname])
    save_kwargs[pname] = primaries_pooled[pname]
targets_pooled = {}
for name in TARGET_LABELS:
    targets_pooled[name] = np.concatenate(all_targets[name])
    save_kwargs[name] = targets_pooled[name]

for pname, plabel in PRIMARY_LABELS.items():
    pooled_stats[pname] = {}
    primary_pooled = primaries_pooled[pname]
    for name, label in TARGET_LABELS.items():
        target_pooled = targets_pooled[name]
        valid = np.isfinite(primary_pooled) & np.isfinite(target_pooled)
        r, pr = pearsonr(primary_pooled[valid], target_pooled[valid])
        rs, prs = spearmanr(primary_pooled[valid], target_pooled[valid])
        print(f'  {plabel:<10} vs. {label:<12} n={valid.sum():<5} Pearson r={r:+.3f} (p={pr:.2e})   Spearman rho={rs:+.3f} (p={prs:.2e})')
        pooled_stats[pname][name] = dict(r=r, pr=pr, rs=rs, prs=prs, n=int(valid.sum()))
print('=' * 70)

np.savez(OUT_DIR / 'decomposition_vs_global_pooled.npz', **save_kwargs)

with open(OUT_DIR / 'decomposition_vs_global_summary.md', 'w') as f:
    f.write('# osc_frac/sigma_osc/sigma_nn vs. global IV-FDT magnitude metrics -- summary\n\n')
    for pname, plabel in PRIMARY_LABELS.items():
        for name, label in TARGET_LABELS.items():
            f.write(f'## {plabel} vs. {label}\n\n')
            f.write(f"### Pooled (n={pooled_stats[pname][name]['n']})\n\n")
            f.write('| Pearson r | p | Spearman rho | p |\n|---|---|---|---|\n')
            ps = pooled_stats[pname][name]
            f.write(f"| {ps['r']:+.3f} | {ps['pr']:.2e} | {ps['rs']:+.3f} | {ps['prs']:.2e} |\n\n")
            f.write('### Per task\n\n')
            f.write('| Task | n | Pearson r | p | Spearman rho | p |\n|---|---|---|---|---|---|\n')
            for task in TASKS:
                ts_ = per_task_results[task][pname][name]
                f.write(f"| {task} | {ts_['n']} | {ts_['r']:+.3f} | {ts_['pr']:.2e} | {ts_['rs']:+.3f} | {ts_['prs']:.2e} |\n")
            f.write('\n')

print(f'\nSaved: {OUT_DIR}/decomposition_vs_global_{{TASK}}.npz, decomposition_vs_global_pooled.npz, decomposition_vs_global_summary.md')
