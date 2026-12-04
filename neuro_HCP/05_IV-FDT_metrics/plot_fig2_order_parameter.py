"""Main-text Fig. 2: I_tot, rho_brk, I_sym and I_skew RMS per condition.

2x2 half-violin/box/swarm panel with the same tests as the global-metrics
panel in 05_IV-FDT_metrics.ipynb (paired Wilcoxon vs REST1, BH-FDR,
rank-biserial r), in the layout used by the manuscript: tab10 colours,
REST1 first and the tasks in alphabetical order.

Usage:
    MPLBACKEND=Agg python 05_IV-FDT_metrics/plot_fig2_order_parameter.py

Writes output/Ceff1_Tau{FIT_TAU}_subject_var/fig2_neuro_order_parameter_panel.{pdf,png}.
"""
import sys as _sys
from pathlib import Path as _Path

for _p in (_Path(__file__).resolve().parent, *_Path(__file__).resolve().parents):
    if (_p / 'src' / 'fdt').is_dir():
        _sys.path.insert(0, str(_p / 'src'))
        break

import matplotlib.pyplot as plt
import numpy as np
import scipy.io

from fdt.boxswarm import plot_half_violin_box_swarm
from fdt.config import FIT_TAG, FIT_TAU, PROJECT_ROOT
from fdt.plot_config import apply_plot_config

TASKS = ['REST1', 'EMOTION', 'GAMBLING', 'LANGUAGE', 'MOTOR', 'RELATIONAL', 'SOCIAL', 'WM']
COLORS = list(plt.get_cmap('tab10').colors[:len(TASKS)])
METRICS_DIR = PROJECT_ROOT / 'FDT_Metrics_HCP' / 'Subjects'
OUT_DIR = PROJECT_ROOT / '05_IV-FDT_metrics' / 'output' / f'Ceff1_Tau{FIT_TAU}_subject_var'
OUT_DIR.mkdir(parents=True, exist_ok=True)

PLOT_DPI, _ = apply_plot_config('nature')
FONT_SCALE = 1.2

g = {k: [] for k in ('tot', 'skew', 'sym')}
for t in TASKS:
    d = scipy.io.loadmat(str(METRICS_DIR / (
        f'Ivar_metrics_Subjects_{t}_Ceffnorm_[1]_Tau_[{FIT_TAU}]_Freqs_[subject]_{FIT_TAG}_dk62.mat')))
    for k in g:
        g[k].append(d[f'I_inf_var_global_{k}_RMS_sub'].ravel())
tot, skew, sym = (np.array(g[k]) for k in ('tot', 'skew', 'sym'))
rho = skew / (skew + sym)

panels = [
    (tot, r'$I_{\mathrm{tot}}\,\mathrm{RMS}$'),
    (rho, r'$\rho_{\mathrm{brk}}=\Vert A\Vert/(\Vert A\Vert+\Vert S\Vert)$'),
    (sym, r'$I_{\mathrm{sym}}\,\mathrm{RMS}$'),
    (skew, r'$I_{\mathrm{skew}}\,\mathrm{RMS}$'),
]
test_pairs = [('REST1', t) for t in TASKS[1:]]

fig, axes = plt.subplots(2, 2, figsize=(12, 12))
for k, (ax, (values, title)) in enumerate(zip(axes.ravel(), panels)):
    plot_half_violin_box_swarm(
        ax=ax, dataset=[values[i] for i in range(len(TASKS))], labels=TASKS,
        violin_palette=COLORS, box_palette=COLORS, swarm_palette=COLORS,
        font_scale=FONT_SCALE * 0.9, point_size=2, plot_title=title, y_axis_label='',
        show_p_values=True, ygrid=True, saveplot=False, dpi=PLOT_DPI,
        test_type='wilcoxon', correction='fdr_bh', show_effect_size=True,
        test_pairs=test_pairs, sig_scale='pval', bracket_gap_factor=0.9,
        text_offset_gap=1.3, x_ticks_rotation=35,
    )
    if k < 2:
        ax.set_xticklabels([])
        ax.tick_params(axis='x', bottom=False, labelbottom=False)
        ax.set_xlabel('')
plt.tight_layout(h_pad=4)
for ext in ('pdf', 'png'):
    fig.savefig(OUT_DIR / f'fig2_neuro_order_parameter_panel.{ext}', dpi=PLOT_DPI, bbox_inches='tight')
print('saved', OUT_DIR / 'fig2_neuro_order_parameter_panel.pdf')
