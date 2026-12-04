#!/usr/bin/env python3
"""
Raincloud plot comparing REST1 vs Wake (W) only - unpaired test.
"""
import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import sys
from pathlib import Path
for _p in (Path.cwd(), *Path.cwd().parents):
    if (_p / 'src' / 'fdt').is_dir():
        sys.path.insert(0, str(_p / 'src'))
        break

from fdt.boxswarm import plot_half_violin_box_swarm

HERE = Path(__file__).resolve().parent
METRICS_DIR = HERE
OUT_DIR = METRICS_DIR / 'output_raincloud'
OUT_DIR.mkdir(exist_ok=True)

TASKS = ['W', 'REST1']
# W blue; REST1 in the same Reds shade as in plot_raincloud_comparison.py
TASK_COLORS = ['tab:blue', tuple(plt.get_cmap('Reds')(0.35))]

METRICS = [
    ('I_inf_var_global_self_RMS_sub', r'$I_{\mathrm{self}}^{\mathrm{RMS}}$'),
    ('I_inf_var_global_cross_RMS_sub', r'$I_{\mathrm{cross}}^{\mathrm{RMS}}$'),
    ('I_inf_var_global_tot_RMS_sub', r'$I_{\mathrm{tot}}^{\mathrm{RMS}}$'),
    ('I_inf_var_global_skew_RMS_sub', r'$I_{\mathrm{skew}}^{\mathrm{RMS}}$'),
    ('I_inf_var_global_sym_RMS_sub', r'$I_{\mathrm{sym}}^{\mathrm{RMS}}$'),
]

def load_task_metrics(task, metric_key):
    if task == 'REST1':
        fname = f'Ivar_metrics_Subjects_{task}_Ceffnorm_[1]_Tau_[3]_Freqs_[subject]_nstarts_[10]_loss_[mse_norm]_dk62.mat'
    else:  # W
        fname = f'Ivar_metrics_Subjects_{task}_Ceffnorm_[1]_Tau_[1]_Freqs_[subject]_nstarts_[10]_loss_[mse_norm]_dk62.mat'
    fpath = METRICS_DIR / fname
    data = scipy.io.loadmat(fpath)
    return data[metric_key].flatten()

print('Loading REST1 vs W...')
for metric_key, metric_label in METRICS:
    rest1_vals = load_task_metrics('REST1', metric_key)
    w_vals = load_task_metrics('W', metric_key)
    print(f'  REST1: {len(rest1_vals)} subjects, W: {len(w_vals)} subjects')
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    plot_half_violin_box_swarm(
        ax=ax,
        dataset=[w_vals, rest1_vals],
        labels=TASKS,
        violin_palette=TASK_COLORS,
        box_palette=TASK_COLORS,
        swarm_palette=TASK_COLORS,
        font_scale=1.2,
        point_size=4,
        plot_title=f'{metric_label}: Wake (n={len(w_vals)}) vs REST1 (n={len(rest1_vals)})',
        y_axis_label=metric_label,
        show_p_values=True,
        ygrid=True,
        test_type='mannwhitney',
        correction='fdr_bh',
        show_effect_size=True,
        test_pairs=[('W', 'REST1')],
        sig_scale='pval',
        sig_position_scale=1.0,
        bracket_gap_factor=1.1,
        text_offset_gap=1.1,
        x_ticks_rotation=0,
        bias=0.1,  # box / swarm / half-violin spacing (default 0.2)
    )
    
    plt.tight_layout()
    stem = f'raincloud_REST1_vs_W_{metric_key}'
    for ext in ('png', 'pdf'):
        fig.savefig(OUT_DIR / f'{stem}.{ext}', dpi=300, bbox_inches='tight')
    print(f'  Saved: {stem}.png + .pdf')
    plt.close()

print(f'\nDone! Figures saved to {OUT_DIR}')