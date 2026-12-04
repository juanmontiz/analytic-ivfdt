"""Generalised D^(gen)/P^(gen) vs. Deco et al. (2023) D^(Deco)/P^(Deco) -- HCP dk62.

Moved here 2026-09-08 from the main pipeline's `08_perturbability.ipynb`
(that notebook's Part 1 only -- Part 2's exploratory YEO7-profile/
raincloud/rho_brk-correlation sections were reviewed and dropped: real
bugs (shared colorscale hiding 6/8 conditions, a stale/wrong printed
top-network claim, missing significance tests) and, more importantly, a
genuine unresolved direction-disagreement with Deco et al. (2023)'s own
published task-ranking that this project's own data could not explain.
Part 1 alone is what survived that review).

This is a formula-EQUIVALENCE validation, not a result-replication: it
shows this project's general D^(gen)/P^(gen) -- defined for ANY noise
covariance Q -- reduces algebraically and numerically to Deco, Lynn, Sanz
Perl & Kringelbach's (2023, Phys. Rev. E 108, 064410) original D/P
construction under their isotropic-noise assumption (Q = sigma^2 I).
Both sides are computed here, on this project's own fitted Hopf
parameters -- no external data or published numbers from Deco 2023 are
used, only their formula (eqs. 13-15 of the PDF).

    chi_inf   = Gamma^{-1}                                [static susceptibility]
    I_inf     = V_inf - (1/2) Gamma^{-1} Q                [raw IV-FDT matrix]
    D_gen_ij  = I_inf_ij / chi_inf_ij                      [this project, general]
    P_gen_j   = sum_i I_inf_ij / sum_i chi_inf_ij          [this project, general]

    beta      = 2 / sigma^2_iso  (sigma^2_iso := across-node mean noise variance)
    D_Deco_ij = beta * D_gen_ij   (exact identity when Q = sigma^2_iso * I)
    P_Deco_j  = beta * P_gen_j    (same identity, column-sum form)

D_Deco/P_Deco are NOT recomputed via Deco's own from-scratch formula here
(that would be redundant -- the algebraic identity above is exact, not
approximate) but via `compute_D_Deco`/`compute_P_Deco`
(`fdt/dij_pj.py`), which implement Deco's eqs. 13-15
directly from V_inf/chi_inf/sigma^2_iso, independently of the gen route --
so the reported Pearson r is a genuine two-route cross-check, not a
tautology.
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
import scipy.io
from scipy.stats import pearsonr
from fdt.config import FIT_TAU, FIT_TAG

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


from fdt.ivfdt_metrics import (
    construct_matrix_A,
    solve_Vinf_from_Lyapunov,
)
from fdt.dij_pj import (
    compute_I_inf,
    compute_chi_inf,
    compute_D_gen,
    compute_P_gen,
    compute_D_Deco,
    compute_P_Deco,
)

TASKS = ['REST1', 'EMOTION', 'GAMBLING', 'LANGUAGE', 'MOTOR', 'RELATIONAL', 'SOCIAL', 'WM']
NPARCELS, PARCELLATION = 62, 'dk62'
GCONST = 1.0
CEFF_NORM_TAG, TAU_TAG, FREQS_TAG = 1, FIT_TAU, 'subject'
# FIT_TAG and FIT_TAU come from fdt.config (single definition)
COLSUM_ABS_FLOOR = 1e-5

HERE = Path(__file__).resolve().parent
PARAM_DIR = HERE.parent.parent / 'Hopf_params_subjects_dk62'
OUT_DIR = HERE / 'output'
OUT_DIR.mkdir(exist_ok=True)


def load_hopf_params(task: str) -> dict:
    fname = f'Hopf_Params_Subjects_{task}_Ceffnorm_[{CEFF_NORM_TAG}]_Tau_[{TAU_TAG}]_Freqs_[{FREQS_TAG}]_{FIT_TAG}_{PARCELLATION}.mat'
    return scipy.io.loadmat(str(PARAM_DIR / fname))


glob_D_gen_by_task, glob_D_deco_by_task = {}, {}
node_P_gen_by_task, node_P_deco_by_task = {}, {}
subject_id_by_task = {}

for task in TASKS:
    hp = load_hopf_params(task)
    a_sub, f_diff_sub, Ceff_sub, sigma_sub = hp['a_sub'], hp['f_diff_sub'], hp['Ceff_sub'], hp['sigma_sub']
    subject_id = hp['subject_id'].flatten()
    n_sub = a_sub.shape[0]

    D_gen = np.full(n_sub, np.nan)
    D_deco = np.full(n_sub, np.nan)
    P_gen = np.full((n_sub, NPARCELS), np.nan)
    P_deco = np.full((n_sub, NPARCELS), np.nan)

    iterator = tqdm(range(n_sub), desc=task, leave=True) if HAS_TQDM else range(n_sub)
    for isub in iterator:
        omega = 2 * np.pi * f_diff_sub[isub]
        A = construct_matrix_A(a_sub[isub], omega, Ceff_sub[isub], GCONST)
        Gamma = -A
        sigma_2N = np.concatenate([sigma_sub[isub], sigma_sub[isub]])
        Q = np.diag(sigma_2N ** 2)

        Vinf = solve_Vinf_from_Lyapunov(Gamma, Q)
        I_inf_full = compute_I_inf(Gamma, Vinf, Q)
        chi_full = compute_chi_inf(Gamma)
        I_raw = I_inf_full[:NPARCELS, :NPARCELS]
        chi = chi_full[:NPARCELS, :NPARCELS]

        D_gen_ij = compute_D_gen(I_raw, chi)
        P_gen_j = compute_P_gen(I_raw, chi, colsum_abs_floor=COLSUM_ABS_FLOOR)

        Vinf_x = Vinf[:NPARCELS, :NPARCELS]
        sigma2_iso = float(np.mean(sigma_sub[isub] ** 2))
        beta_iso = 2.0 / sigma2_iso
        D_deco_ij = compute_D_Deco(Vinf_x, chi, sigma2_iso)
        P_deco_j = compute_P_Deco(Vinf_x, chi, sigma2_iso, colsum_abs_floor=COLSUM_ABS_FLOOR)

        D_gen[isub] = np.sqrt(np.nanmean(D_gen_ij.flatten() ** 2))
        D_deco[isub] = np.sqrt(np.nanmean(D_deco_ij.flatten() ** 2)) / beta_iso
        P_gen[isub] = P_gen_j
        P_deco[isub] = P_deco_j / beta_iso

    glob_D_gen_by_task[task] = D_gen
    glob_D_deco_by_task[task] = D_deco
    node_P_gen_by_task[task] = P_gen
    node_P_deco_by_task[task] = P_deco
    subject_id_by_task[task] = subject_id

    valid_d = np.isfinite(D_gen) & np.isfinite(D_deco)
    r_d, p_d = pearsonr(D_gen[valid_d], D_deco[valid_d])
    valid_p = np.isfinite(P_gen.ravel()) & np.isfinite(P_deco.ravel())
    r_p, p_p = pearsonr(P_gen.ravel()[valid_p], P_deco.ravel()[valid_p])
    print(f'[{task}]  n={n_sub}  D_tot: r={r_d:.6f} (p={p_d:.2e})   P_node: r={r_p:.6f} (p={p_p:.2e})')

    np.savez(OUT_DIR / f'perturbability_vs_deco_{task}.npz', task=task, subject_id=subject_id,
              D_gen=D_gen, D_deco_over_beta=D_deco, P_gen=P_gen, P_deco_over_beta=P_deco)

D_gen_pool = np.concatenate([glob_D_gen_by_task[t] for t in TASKS])
D_deco_pool = np.concatenate([glob_D_deco_by_task[t] for t in TASKS])
P_gen_pool = np.concatenate([node_P_gen_by_task[t].ravel() for t in TASKS])
P_deco_pool = np.concatenate([node_P_deco_by_task[t].ravel() for t in TASKS])
tasks_D_pooled = np.concatenate([np.full(len(glob_D_gen_by_task[t]), t) for t in TASKS])

mask_d = np.isfinite(D_gen_pool) & np.isfinite(D_deco_pool)
r_D, p_D = pearsonr(D_gen_pool[mask_d], D_deco_pool[mask_d])
mask_p = np.isfinite(P_gen_pool) & np.isfinite(P_deco_pool)
r_P, p_P = pearsonr(P_gen_pool[mask_p], P_deco_pool[mask_p])

print('\n' + '=' * 78)
print('POOLED (all 8 conditions) — analytic (gen) vs Deco (2023) agreement')
print('=' * 78)
print(f'Pearson r (D_tot^gen vs D_tot^Deco/beta) = {r_D:.6f}  (p={p_D:.2e}, n={int(mask_d.sum())})')
print(f'Pearson r (P_j^gen   vs P_j^Deco/beta)   = {r_P:.6f}  (p={p_P:.2e}, n={int(mask_p.sum())})')
print('=' * 78)

np.savez(OUT_DIR / 'perturbability_vs_deco_pooled.npz',
          D_gen=D_gen_pool, D_deco_over_beta=D_deco_pool, task=tasks_D_pooled,
          P_gen=P_gen_pool, P_deco_over_beta=P_deco_pool,
          r_D=r_D, p_D=p_D, r_P=r_P, p_P=p_P)

with open(OUT_DIR / 'perturbability_vs_deco_summary.md', 'w') as f:
    f.write('# Generalised D/P vs. Deco (2023) D/P -- summary\n\n')
    f.write('## Pooled (all 8 conditions)\n\n')
    f.write('| Comparison | n | Pearson r | p |\n|---|---|---|---|\n')
    f.write(f"| D_tot^gen vs D_tot^Deco/beta | {int(mask_d.sum())} | {r_D:.6f} | {p_D:.2e} |\n")
    f.write(f"| P_j^gen vs P_j^Deco/beta | {int(mask_p.sum())} | {r_P:.6f} | {p_P:.2e} |\n\n")
    f.write('## Per task\n\n')
    f.write('| Task | n_sub | D_tot r | D_tot p | n_node | P_node r | P_node p |\n|---|---|---|---|---|---|---|\n')
    for t in TASKS:
        dg, dd = glob_D_gen_by_task[t], glob_D_deco_by_task[t]
        pg, pd_ = node_P_gen_by_task[t].ravel(), node_P_deco_by_task[t].ravel()
        vd = np.isfinite(dg) & np.isfinite(dd)
        vp = np.isfinite(pg) & np.isfinite(pd_)
        rd_t, pd_t = pearsonr(dg[vd], dd[vd])
        rp_t, pp_t = pearsonr(pg[vp], pd_[vp])
        f.write(f"| {t} | {int(vd.sum())} | {rd_t:.6f} | {pd_t:.2e} | {int(vp.sum())} | {rp_t:.6f} | {pp_t:.2e} |\n")

print(f'\nSaved: {OUT_DIR}/perturbability_vs_deco_{{TASK}}.npz, perturbability_vs_deco_pooled.npz, perturbability_vs_deco_summary.md')
