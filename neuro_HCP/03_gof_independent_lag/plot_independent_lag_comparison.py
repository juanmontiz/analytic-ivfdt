"""Violin comparison: fitting-lag vs independent-lag r_COVtau, all 8 tasks.

Same plotting style as 02_gof_fixed_lag/GoF_LinHopf_comparison.ipynb
(§4 "Subject-level distributions"): matplotlib violinplot, showmedians +
showextrema, coloured bodies at alpha=0.4, gray extrema/bars, dark median
line, tasks on x (rotated 45 deg), y in [0,1], 150 dpi PNG+PDF.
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

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from fdt.config import FIT_TAU, FIT_TAG, INDEP_TAU

TASKS = ['REST1', 'EMOTION', 'GAMBLING', 'LANGUAGE', 'MOTOR', 'RELATIONAL', 'SOCIAL', 'WM']

HERE = Path(__file__).resolve().parent
FITLAG_DIR = HERE.parent / '02_gof_fixed_lag' / 'output'
INDEP_DIR = HERE / 'output'


def _violin(ax, data_by_task, task_labels, color):
    parts = ax.violinplot(data_by_task, positions=range(len(task_labels)),
                           showmedians=True, showextrema=True)
    for pc in parts['bodies']:
        pc.set_facecolor(color)
        pc.set_alpha(0.4)
        pc.set_edgecolor('none')
    parts['cmedians'].set_color('#333')
    parts['cmedians'].set_linewidth(1.2)
    parts['cbars'].set_color('gray')
    parts['cbars'].set_linewidth(0.6)
    parts['cmaxes'].set_color('gray')
    parts['cmaxes'].set_linewidth(0.6)
    parts['cmins'].set_color('gray')
    parts['cmins'].set_linewidth(0.6)
    ax.set_xticks(range(len(task_labels)))
    ax.set_xticklabels(task_labels, rotation=45, ha='right', fontsize=7)
    ax.set_ylim(0, 1)


fitlag_by_task = {}
indep_by_task = {}
for task in TASKS:
    d_fit = np.load(FITLAG_DIR / f'GoF_{task}_Ceffnorm[1]_Tau[{FIT_TAU}]_Freqs[subject]_{FIT_TAG}.npz', allow_pickle=True)
    vals = d_fit['r_COVtau_sub']
    fitlag_by_task[task] = vals[~np.isnan(vals)]

    d_indep = np.load(INDEP_DIR / f'independent_lag_{task}_Tau_[{FIT_TAU}]_{FIT_TAG}.npz', allow_pickle=True)
    vals = d_indep['r_covtau_indep_sub']
    indep_by_task[task] = vals[~np.isnan(vals)]

fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))

_violin(axes[0], [fitlag_by_task[t] for t in TASKS], TASKS, '#cb181d')
axes[0].set_ylabel(r'$r$ COV$_\tau$')
axes[0].set_title(rf'Fitting lag ($\tau={FIT_TAU}$ TR) — in-sample', fontsize=8.5)

_violin(axes[1], [indep_by_task[t] for t in TASKS], TASKS, '#238b45')
axes[1].set_ylabel(r'$r$ COV$_\tau$')
axes[1].set_title(rf'Independent lag ($\tau={INDEP_TAU}$ TR) — never fit', fontsize=8.5)

fig.suptitle('Subject Distributions — Fitting lag vs. independent-lag validation (Ceffnorm[1], Freqs[subject])',
             fontsize=10)
plt.tight_layout()

save_path = INDEP_DIR / f'comparison_violin_fitlag_vs_independent_Tau_[{FIT_TAU}]_{FIT_TAG}'
fig.savefig(str(save_path) + '.png', dpi=150, bbox_inches='tight')
fig.savefig(str(save_path) + '.pdf', dpi=150, bbox_inches='tight')
plt.show()
print(f'Saved: {save_path}.png / .pdf')
