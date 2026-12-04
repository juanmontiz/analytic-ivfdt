#!/usr/bin/env python3
"""
Raincloud plot comparing HCP tasks with Wake (W) and N3 sleep.
Global variance-normalized IV-FDT metrics.

Order: N3, W, REST1, then the other HCP tasks. Tests:
  N3 vs W       unpaired Mann-Whitney (different subjects)
  W vs REST1    unpaired Mann-Whitney (different datasets)
  REST1 vs task paired Wilcoxon (same HCP subjects, same order in every file)
Brackets show only the BH-FDR corrected p-value tier (*, **, ***); consecutive
REST1-vs-task brackets with the same tier are stacked tightly under one label.

Also writes, per metric, a p-value matrix of every HCP task pair (paired
Wilcoxon, BH-FDR across the 28 pairs of that metric).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (Path.cwd(), *Path.cwd().parents):
    if (_p / 'src' / 'fdt').is_dir():
        sys.path.insert(0, str(_p / 'src'))
        break

import numpy as np
import scipy.io
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from statsmodels.stats.multitest import multipletests
from fdt.boxswarm import plot_half_violin_box_swarm
from fdt.pvalues import compute_p_value

METRICS_DIR = HERE
OUT_DIR = METRICS_DIR / 'output_raincloud'
OUT_DIR.mkdir(exist_ok=True)

# Task definitions. Plot order: N3, W, REST1, then the other HCP tasks sorted
# by increasing median I_tot (set after loading, below).
HCP_TASKS = ['REST1', 'EMOTION', 'GAMBLING', 'LANGUAGE', 'MOTOR', 'RELATIONAL', 'SOCIAL', 'WM']
WS_TASKS = ['W', 'N3']
ALL_TASKS = ['N3', 'W'] + HCP_TASKS

# Metrics to plot
METRICS = [
    ('I_inf_var_global_self_RMS_sub', r'$I_{\mathrm{self}}^{\mathrm{RMS}}$'),
    ('I_inf_var_global_cross_RMS_sub', r'$I_{\mathrm{cross}}^{\mathrm{RMS}}$'),
    ('I_inf_var_global_tot_RMS_sub', r'$I_{\mathrm{tot}}^{\mathrm{RMS}}$'),
    ('I_inf_var_global_skew_RMS_sub', r'$I_{\mathrm{skew}}^{\mathrm{RMS}}$'),
    ('I_inf_var_global_sym_RMS_sub', r'$I_{\mathrm{sym}}^{\mathrm{RMS}}$'),
    ('rho_brk_sub', r'$\rho_{\mathrm{brk}}$'),  # derived below, after loading
]

# Fixed y-axis ticks per metric (4 labels, as matplotlib picks for I_tot in
# Fig. 2a); metrics not listed keep matplotlib's automatic ticks.
Y_TICKS = {
    'rho_brk_sub': [0.01, 0.02, 0.03, 0.04],   # Fig. 2c
}

def task_file(task):
    """Subject-level IV-FDT .mat file for a task."""
    if task in HCP_TASKS:
        fname = f'Ivar_metrics_Subjects_{task}_Ceffnorm_[1]_Tau_[3]_Freqs_[subject]_nstarts_[10]_loss_[mse_norm]_dk62.mat'
    else:
        fname = f'Ivar_metrics_Subjects_{task}_Ceffnorm_[1]_Tau_[1]_Freqs_[subject]_nstarts_[10]_loss_[mse_norm]_dk62.mat'
    return METRICS_DIR / fname

# Load all metrics
print('Loading metrics...')
task_data = {t: scipy.io.loadmat(task_file(t)) for t in ALL_TASKS}

# Bounded order parameter rho_brk = I_skew / (I_skew + I_sym) in [0, 1]
# (same definition as 05_IV-FDT_metrics.ipynb)
for t, d in task_data.items():
    sk = d['I_inf_var_global_skew_RMS_sub'].ravel()
    sy = d['I_inf_var_global_sym_RMS_sub'].ravel()
    d['rho_brk_sub'] = np.where((sk + sy) > 0, sk / np.where((sk + sy) > 0, sk + sy, 1), np.nan)

# REST1-vs-task tests are paired, so every HCP file must list the same
# subjects in the same order.
_ref_ids = task_data['REST1']['subject_id'].ravel()
for t in HCP_TASKS:
    assert np.array_equal(task_data[t]['subject_id'].ravel(), _ref_ids), \
        f'{t}: subject order differs from REST1'

# Sort the non-REST1 HCP tasks by increasing median I_tot; the same order is
# used in every figure.
SORT_KEY = 'I_inf_var_global_tot_RMS_sub'
_others = sorted(HCP_TASKS[1:], key=lambda t: np.median(task_data[t][SORT_KEY]))
HCP_TASKS = ['REST1'] + _others
ALL_TASKS = ['N3', 'W'] + HCP_TASKS
print('Task order (median I_tot):', ', '.join(
    f'{t} {np.median(task_data[t][SORT_KEY]):.4f}' for t in ALL_TASKS))

# Colors: N3 orange, W blue, HCP tasks in shades of Reds, darker for larger
# median I_tot (REST1 lightest)
_reds = plt.get_cmap('Reds')(np.linspace(0.35, 0.9, len(HCP_TASKS)))
TASK_COLORS = ['tab:orange', 'tab:blue'] + [tuple(c) for c in _reds]

# Test pairs and per-pair tests (default test_type below is unpaired Mann-Whitney)
TEST_PAIRS = [('N3', 'W'), ('W', 'REST1')] + [('REST1', t) for t in HCP_TASKS[1:]]
PAIR_TEST_TYPES = {('REST1', t): 'wilcoxon' for t in HCP_TASKS[1:]}

all_data = {metric_key: [] for metric_key, _ in METRICS}
for task in ALL_TASKS:
    for metric_key, _ in METRICS:
        vals = task_data[task][metric_key].flatten()
        all_data[metric_key].append(vals)
        print(f'  {task} {metric_key}: {len(vals)} subjects')

n_hcp = len(_ref_ids)
n_ws = len(task_data['W']['subject_id'].ravel())

# Plot each metric
for metric_key, metric_label in METRICS:
    print(f'\nPlotting {metric_label}...')

    values_by_task = all_data[metric_key]

    fig, ax = plt.subplots(figsize=(14, 8))

    plot_half_violin_box_swarm(
        ax=ax,
        dataset=values_by_task,
        labels=ALL_TASKS,
        violin_palette=list(TASK_COLORS),
        box_palette=list(TASK_COLORS),
        swarm_palette=list(TASK_COLORS),
        font_scale=1.0,
        point_size=3,
        plot_title=f'{metric_label} across tasks (HCP n={n_hcp}, W/N3 n={n_ws})',
        y_axis_label=metric_label,
        show_p_values=True,
        ygrid=True,
        test_type='mannwhitney',
        correction='fdr_bh',
        show_effect_size=False,
        test_pairs=TEST_PAIRS,
        pair_test_types=PAIR_TEST_TYPES,
        sig_scale='pvalue',
        sig_position_scale=1.0,
        bracket_gap_factor=1.1,
        text_offset_gap=1.1,
        compact_shared=True,  # REST1-vs-task brackets with equal stars: one label
        x_ticks_rotation=45,
        bias=0.12,  # box / swarm / half-violin spacing (default 0.2)
    )
    if metric_key in Y_TICKS:
        ylim = ax.get_ylim()
        ax.set_yticks(Y_TICKS[metric_key])
        ax.set_ylim(ylim)            # ticks must not change the view range

    plt.tight_layout()
    stem = f'raincloud_{metric_key}'
    for ext in ('png', 'pdf'):
        fig.savefig(OUT_DIR / f'{stem}.{ext}', dpi=300, bbox_inches='tight')
    print(f'  Saved: {stem}.png + .pdf')
    plt.close()


# ── p-value matrices: every HCP task pair, paired Wilcoxon, BH-FDR per metric ──
def _stars(p):
    return '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < 0.05 else 'n.s.'


def _sig_level(p):
    """0 = n.s., 1 = *, 2 = **, 3 = ***"""
    return 3 if p < 1e-3 else 2 if p < 1e-2 else 1 if p < 0.05 else 0


# One fixed colour per significance tier (grey for n.s., then darker reds)
SIG_LABELS = ['n.s.', '*  p<0.05', '**  p<0.01', '***  p<0.001']
SIG_CMAP = ListedColormap(['#e6e6e6', '#fcbba1', '#fb6a4a', '#a50f15'])
SIG_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], SIG_CMAP.N)

n_t = len(HCP_TASKS)
iu = [(i, j) for i in range(n_t) for j in range(i + 1, n_t)]
for metric_key, metric_label in METRICS:
    vals = {t: task_data[t][metric_key].ravel() for t in HCP_TASKS}
    p_raw = np.array([compute_p_value(vals[HCP_TASKS[i]], vals[HCP_TASKS[j]],
                                      test_type='wilcoxon') for i, j in iu])
    p_fdr = multipletests(p_raw, method='fdr_bh')[1]

    P = np.full((n_t, n_t), np.nan)
    for (i, j), p in zip(iu, p_fdr):
        P[i, j] = P[j, i] = p

    # Lower triangle only; colour and text = significance tier of p_FDR
    show = np.tril(np.ones((n_t, n_t), bool), k=-1)
    L = np.full((n_t, n_t), np.nan)
    L[show] = [_sig_level(p) for p in P[show]]

    fig, ax = plt.subplots(figsize=(7, 6))
    # Drop the all-empty first row / last column of the lower triangle
    im = ax.imshow(L[1:, :-1], cmap=SIG_CMAP, norm=SIG_NORM)
    for i, j in zip(*np.nonzero(show)):
        ax.text(j, i - 1, _stars(P[i, j]), ha='center', va='center', fontsize=9,
                color='white' if L[i, j] == 3 else 'black')
    ax.set_xticks(range(n_t - 1), HCP_TASKS[:-1], rotation=45, ha='right')
    ax.set_yticks(range(n_t - 1), HCP_TASKS[1:])
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, ticks=range(4))
    cb.ax.set_yticklabels(SIG_LABELS)
    cb.set_label(r'$p_{\mathrm{FDR}}$ (BH)')
    ax.set_title(f'{metric_label}: HCP task pairs (paired Wilcoxon, BH-FDR, n={n_hcp})')
    plt.tight_layout()
    stem = f'pvalue_matrix_{metric_key}'
    for ext in ('png', 'pdf'):
        fig.savefig(OUT_DIR / f'{stem}.{ext}', dpi=300, bbox_inches='tight')
    plt.close()

    with open(OUT_DIR / f'{stem}.csv', 'w') as f:
        f.write('task1,task2,p_raw,p_fdr_bh,sig\n')
        for (i, j), pr, pf in zip(iu, p_raw, p_fdr):
            f.write(f'{HCP_TASKS[i]},{HCP_TASKS[j]},{pr:.3e},{pf:.3e},{_stars(pf)}\n')
    print(f'  Saved: {stem}.png + .pdf + .csv '
          f'({np.sum(p_fdr < 0.05)}/{len(iu)} pairs p_FDR<0.05)')

print(f'\nDone! Figures saved to {OUT_DIR}')
