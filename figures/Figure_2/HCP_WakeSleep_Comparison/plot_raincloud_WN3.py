#!/usr/bin/env python3
"""
Raincloud plot comparing Wake (W) and N3 sleep only (no HCP tasks).
Global variance-normalized IV-FDT metrics.

Order: N3, W. Test:
  N3 vs W       unpaired Mann-Whitney (different subjects)
Bracket shows only the p-value tier (*, **, ***).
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
from fdt.boxswarm import plot_half_violin_box_swarm

METRICS_DIR = HERE
OUT_DIR = METRICS_DIR / 'output_raincloud_WN3'
OUT_DIR.mkdir(exist_ok=True)

TASKS = ['N3', 'W']
TASK_COLORS = ['tab:orange', 'tab:blue']

# Metrics to plot
METRICS = [
    ('I_inf_var_global_self_RMS_sub', r'$I_{\mathrm{self}}^{\mathrm{RMS}}$'),
    ('I_inf_var_global_cross_RMS_sub', r'$I_{\mathrm{cross}}^{\mathrm{RMS}}$'),
    ('I_inf_var_global_tot_RMS_sub', r'$I_{\mathrm{tot}}^{\mathrm{RMS}}$'),
    ('I_inf_var_global_skew_RMS_sub', r'$I_{\mathrm{skew}}^{\mathrm{RMS}}$'),
    ('I_inf_var_global_sym_RMS_sub', r'$I_{\mathrm{sym}}^{\mathrm{RMS}}$'),
    ('rho_brk_sub', r'$\rho_{\mathrm{brk}}$'),  # derived below, after loading
]

def task_file(task):
    """Subject-level IV-FDT .mat file for a task."""
    fname = f'Ivar_metrics_Subjects_{task}_Ceffnorm_[1]_Tau_[1]_Freqs_[subject]_nstarts_[10]_loss_[mse_norm]_dk62.mat'
    return METRICS_DIR / fname

# Load all metrics
print('Loading metrics...')
task_data = {t: scipy.io.loadmat(task_file(t)) for t in TASKS}

# Bounded order parameter rho_brk = I_skew / (I_skew + I_sym) in [0, 1]
# (same definition as 05_IV-FDT_metrics.ipynb)
for t, d in task_data.items():
    sk = d['I_inf_var_global_skew_RMS_sub'].ravel()
    sy = d['I_inf_var_global_sym_RMS_sub'].ravel()
    d['rho_brk_sub'] = np.where((sk + sy) > 0, sk / np.where((sk + sy) > 0, sk + sy, 1), np.nan)

n_sub = {t: len(task_data[t]['subject_id'].ravel()) for t in TASKS}

# Plot each metric
for metric_key, metric_label in METRICS:
    print(f'\nPlotting {metric_label}...')

    values_by_task = [task_data[t][metric_key].flatten() for t in TASKS]

    fig, ax = plt.subplots(figsize=(6, 8))

    plot_half_violin_box_swarm(
        ax=ax,
        dataset=values_by_task,
        labels=TASKS,
        violin_palette=list(TASK_COLORS),
        box_palette=list(TASK_COLORS),
        swarm_palette=list(TASK_COLORS),
        font_scale=1.0,
        point_size=3,
        plot_title=f'{metric_label}', #: N3 (n={n_sub["N3"]}) vs W (n={n_sub["W"]})',
        y_axis_label=metric_label,
        show_p_values=True,
        ygrid=True,
        test_type='mannwhitney',
        correction='fdr_bh',
        show_effect_size=False,
        test_pairs=[('N3', 'W')],
        sig_scale='pvalue',
        sig_position_scale=1.0,
        bracket_gap_factor=1.1,
        text_offset_gap=1.1,
        x_ticks_rotation=0,
        bias=0.12,  # box / swarm / half-violin spacing (default 0.2)
    )

    plt.tight_layout()
    stem = f'raincloud_{metric_key}'
    for ext in ('png', 'pdf'):
        fig.savefig(OUT_DIR / f'{stem}.{ext}', dpi=300, bbox_inches='tight')
    print(f'  Saved: {stem}.png + .pdf')
    plt.close()

print(f'\nDone! Figures saved to {OUT_DIR}')
