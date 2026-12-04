"""INSIDEOUT non-reversibility index vs. three analytical targets -- HCP dk62.

Targets:
- rho_brk: this project's main-text headline order parameter.
- RMS(J_ss): the raw probability-current magnitude rho_brk is built from.
- I_tot_RMS: NOT an irreversibility measure -- a magnitude-only
  specificity control, to check whether I(T) tracks directional structure
  specifically or just overall signal magnitude.

Implements Deco, Sanz Perl, Bocaccio, Tagliazucchi & Kringelbach, "The
INSIDEOUT framework provides precise signatures of the balance of
intrinsic and extrinsic dynamics in brain states" (Communications Biology
5:572, 2022, doi:10.1038/s42003-022-03505-7). No ML, no discretization;
the paper's own human-fMRI validation used this exact 62-region
parcellation and these exact 8 HCP conditions.

Method: I(T) = ||FS_forward(T) - FS_reversal(T)||_2, FS_ij(T) =
-0.5*log(1 - corr(x_i(t), x_j(t+T))^2), forward vs. time-reversed BOLD.
T selected via the paper's own two-step autocorrelation procedure (T=5).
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
NPARCELS = 62

T_CANDIDATES = [1, 2, 4, 6, 8]   # small robustness check around the autocorrelation-selected T
CORR_EPS = 1e-6                  # clamp |corr| below 1 to avoid log(0) at T small / near-deterministic pairs

TARGET_LABELS = {'rho_brk': 'rho_brk', 'jss_rms': 'RMS(J_ss)', 'tot_rms': 'I_tot_RMS'}

HERE = Path(__file__).resolve().parent
TS_DIR = HERE.parent.parent / '00_HCP_TS_and_Hopf_parameters' / '0_HCP_TS_raw_dk62'
PARAM_DIR = HERE.parent.parent / 'Hopf_params_subjects_dk62'
METRICS_DIR = HERE.parent.parent / 'FDT_Metrics_HCP' / 'Subjects'
OUT_DIR = HERE / 'output'
OUT_DIR.mkdir(exist_ok=True)

iu, ju = np.triu_indices(NPARCELS, k=1)


def load_raw_timeseries(task):
    return sio.loadmat(str(TS_DIR / f'hcp968_{task}_LR_dk62_raw_timeseries_tmax.mat'))


def load_hopf_params(task):
    fname = f'Hopf_Params_Subjects_{task}_Ceffnorm_[{CEFF_NORM_TAG}]_Tau_[{TAU_TAG}]_Freqs_[{FREQS_TAG}]_{FIT_TAG}_{PARCELLATION}.mat'
    return sio.loadmat(str(PARAM_DIR / fname))


def load_iinf_metrics(task):
    fname = f'Ivar_metrics_Subjects_{task}_Ceffnorm_[{CEFF_NORM_TAG}]_Tau_[{TAU_TAG}]_Freqs_[{FREQS_TAG}]_{FIT_TAG}_{PARCELLATION}.mat'
    return sio.loadmat(str(METRICS_DIR / fname))


def compute_jss_rms(Ceff, a_vec, f_diff, sigma):
    """RMS(J_ss), x-block upper triangle. No refit."""
    omega = 2 * np.pi * f_diff
    A = construct_matrix_A(a_vec, omega, Ceff, GCONST)
    Gamma = -A
    sigma_2N = np.concatenate([sigma, sigma])
    Q = np.diag(sigma_2N ** 2)
    Vinf = solve_Vinf_from_Lyapunov(Gamma, Q)
    L = Gamma @ Vinf
    Jss_x = ((L - L.T) / 2)[:NPARCELS, :NPARCELS]
    return float(np.sqrt(np.mean(Jss_x[iu, ju] ** 2)))


def _shifted_corr_matrix(X, T):
    """X: (N, Tlen) regions x timepoints. Returns (N, N) Pearson corr(x_i(t), x_j(t+T))."""
    A = X[:, :-T]
    B = X[:, T:]
    A = A - A.mean(axis=1, keepdims=True)
    B = B - B.mean(axis=1, keepdims=True)
    A_std = np.sqrt(np.sum(A ** 2, axis=1, keepdims=True))
    B_std = np.sqrt(np.sum(B ** 2, axis=1, keepdims=True))
    A_n = A / np.maximum(A_std, 1e-12)
    B_n = B / np.maximum(B_std, 1e-12)
    return A_n @ B_n.T


def insideout_index(X, T):
    """I(T) = ||FS_forward(T) - FS_reversal(T)||_2 (Frobenius norm)."""
    corr_f = np.clip(_shifted_corr_matrix(X, T), -1 + CORR_EPS, 1 - CORR_EPS)
    FS_forward = -0.5 * np.log(1 - corr_f ** 2)

    X_rev = X[:, ::-1]
    corr_r = np.clip(_shifted_corr_matrix(X_rev, T), -1 + CORR_EPS, 1 - CORR_EPS)
    FS_reversal = -0.5 * np.log(1 - corr_r ** 2)

    return float(np.linalg.norm(FS_forward - FS_reversal))


# ── Step 1: pick T from the data's own autocorrelation (paper's own procedure) ──
print('Selecting T from mean autocorrelation (REST1, all subjects) …')
ts_rest = load_raw_timeseries('REST1')['ts_task_raw']
max_lag = 15
acf_sum = np.zeros(max_lag + 1)
n_acf = 0
for s in range(0, ts_rest.shape[0], 4):
    X = ts_rest[s]
    Xc = X - X.mean(axis=1, keepdims=True)
    var = np.sum(Xc ** 2, axis=1)
    for lag in range(max_lag + 1):
        if lag == 0:
            acf_sum[lag] += 1.0 * X.shape[0]
        else:
            num = np.sum(Xc[:, :-lag] * Xc[:, lag:], axis=1)
            acf_sum[lag] += np.mean(np.where(var > 0, num / np.maximum(var, 1e-12), 0.0)) * X.shape[0]
    n_acf += X.shape[0]
acf_mean = acf_sum / n_acf
T_selected = next((lag for lag in range(1, max_lag + 1) if acf_mean[lag] < 1 / np.e), max_lag)
print(f'  T selected (first lag with ACF < 1/e): T = {T_selected}')

T_list = sorted(set(T_CANDIDATES + [T_selected]))

# ── Step 2: compute I(T) for every subject/condition, at every T in T_list ──
all_I = {T: [] for T in T_list}
all_targets = {k: [] for k in TARGET_LABELS}
all_tasks_flat = []
per_task_stats = {T: {} for T in T_list}

for task in TASKS:
    ts = load_raw_timeseries(task)
    hp = load_hopf_params(task)
    m = load_iinf_metrics(task)

    ts_id = ts['subject_indices'].flatten()
    hp_id = hp['subject_id'].flatten()
    metrics_id = m['subject_id'].flatten()
    n_sub = min(len(ts_id), len(hp_id), len(metrics_id))
    assert np.array_equal(ts_id[:n_sub], hp_id[:n_sub]) and np.array_equal(ts_id[:n_sub], metrics_id[:n_sub]), \
        f'[{task}] subject ordering mismatch.'

    sym = m[f'{METRIC_PREFIX}_global_sym_RMS_sub'].flatten()[:n_sub]
    skew = m[f'{METRIC_PREFIX}_global_skew_RMS_sub'].flatten()[:n_sub]
    rho_brk = np.where((skew + sym) > 0, skew / (skew + sym), np.nan)
    tot_rms = m[f'{METRIC_PREFIX}_global_tot_RMS_sub'].flatten()[:n_sub]

    jss_rms = np.full(n_sub, np.nan)
    for s in range(n_sub):
        try:
            jss_rms[s] = compute_jss_rms(hp['Ceff_sub'][s], hp['a_sub'][s], hp['f_diff_sub'][s], hp['sigma_sub'][s])
        except np.linalg.LinAlgError:
            continue

    targets = {'rho_brk': rho_brk, 'jss_rms': jss_rms, 'tot_rms': tot_rms}

    ts_data = ts['ts_task_raw'][:n_sub]
    I_by_T = {T: np.full(n_sub, np.nan) for T in T_list}
    for s in range(n_sub):
        X = ts_data[s]
        for T in T_list:
            I_by_T[T][s] = insideout_index(X, T)

    print(f'[{task}]  n={n_sub}')
    for T in T_list:
        I_T = I_by_T[T]
        marker = '  <-- selected T' if T == T_selected else ''
        line = f'    T={T:<3}'
        stats_this_T = {}
        for name, label in TARGET_LABELS.items():
            target = targets[name]
            valid = np.isfinite(I_T) & np.isfinite(target)
            r, p = pearsonr(I_T[valid], target[valid])
            stats_this_T[name] = dict(n=int(valid.sum()), r=r, p=p)
            line += f'  {label}:r={r:+.2f}'
        print(line + marker)
        per_task_stats[T][task] = dict(median_I=float(np.nanmedian(I_T)), targets=stats_this_T)
        all_I[T].append(I_T)

    np.savez(OUT_DIR / f'insideout_vs_analytical_{task}.npz', task=task, subject_id=ts_id[:n_sub],
              **targets, **{f'I_T{T}': I_by_T[T] for T in T_list})

    for name in TARGET_LABELS:
        all_targets[name].append(targets[name])
    all_tasks_flat.append(np.full(n_sub, task))

tasks_pooled = np.concatenate(all_tasks_flat)
targets_pooled = {name: np.concatenate(all_targets[name]) for name in TARGET_LABELS}

print('\n' + '=' * 70)
print(f'POOLED (n={len(tasks_pooled)}, all 8 tasks)')
pooled_stats = {}
save_kwargs = {**targets_pooled, 'task': tasks_pooled, 'T_selected': T_selected}
for T in T_list:
    I_pooled = np.concatenate(all_I[T])
    save_kwargs[f'I_T{T}'] = I_pooled
    marker = '  <-- selected T' if T == T_selected else ''
    line = f'  T={T:<3}'
    stats_this_T = {}
    for name, label in TARGET_LABELS.items():
        target_p = targets_pooled[name]
        valid = np.isfinite(I_pooled) & np.isfinite(target_p)
        r, p = pearsonr(I_pooled[valid], target_p[valid])
        rs, ps = spearmanr(I_pooled[valid], target_p[valid])
        stats_this_T[name] = dict(n=int(valid.sum()), r=r, p=p, rs=rs, ps=ps)
        line += f'  {label}:r={r:+.3f}(p={p:.1e})'
    print(line + marker)
    pooled_stats[T] = stats_this_T
print('=' * 70)

np.savez(OUT_DIR / 'insideout_vs_analytical_pooled.npz', **save_kwargs)

with open(OUT_DIR / 'insideout_vs_analytical_summary.md', 'w') as f:
    f.write('# INSIDEOUT non-reversibility I(T) vs. 3 analytical targets -- summary\n\n')
    f.write(f'T selected from data-driven autocorrelation procedure: **T = {T_selected}** '
            f'(also reporting T = {", ".join(str(t) for t in T_list if t != T_selected)} for robustness).\n\n')
    f.write('## Pooled (n=7744), all T\n\n')
    f.write('| T | ' + ' | '.join(TARGET_LABELS.values()) + ' |\n')
    f.write('|---|' + '---|' * len(TARGET_LABELS) + '\n')
    for T in T_list:
        sel = ' **(sel.)**' if T == T_selected else ''
        row = f'| {T}{sel} | '
        row += ' | '.join(f"{pooled_stats[T][n]['r']:+.3f} (p={pooled_stats[T][n]['p']:.1e})" for n in TARGET_LABELS)
        f.write(row + ' |\n')
    f.write('\n## Per task, at the selected T\n\n')
    f.write('| Task | median I(T) | ' + ' | '.join(TARGET_LABELS.values()) + ' |\n')
    f.write('|---|---|' + '---|' * len(TARGET_LABELS) + '\n')
    for task in TASKS:
        ts_ = per_task_stats[T_selected][task]
        row = f"| {task} | {ts_['median_I']:.3f} | "
        row += ' | '.join(f"{ts_['targets'][n]['r']:+.3f} (p={ts_['targets'][n]['p']:.1e})" for n in TARGET_LABELS)
        f.write(row + ' |\n')

print(f'\nSaved: {OUT_DIR}/insideout_vs_analytical_{{TASK}}.npz, insideout_vs_analytical_pooled.npz, '
      f'insideout_vs_analytical_summary.md')
