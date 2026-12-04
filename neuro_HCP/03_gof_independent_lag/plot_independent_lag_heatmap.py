"""Heatmap: fitting-lag vs independent-lag r_COVtau, all 8 tasks.

Same style as 02_gof_fixed_lag/GoF_LinHopf_comparison.ipynb
(§6 "Summary heatmaps"): imshow, RdYlGn colormap, vmin=0.0/vmax=1.0,
per-cell annotated value (white text outside [0.35, 0.75], black inside),
150 dpi PNG+PDF. Rows = tasks; here the two "configs" being compared are
the fitting lag (in-sample) and the independent lag (never fit), rather
than different Ceffnorm/Freqs settings -- same layout, different comparison.
Cell values are the per-task subject-level MEDIAN r_COVtau (not group-level,
since that's the statistic already reported for this check).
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
import pandas as pd
from fdt.config import FIT_TAU, FIT_TAG, INDEP_TAU

TASKS = ['REST1', 'EMOTION', 'GAMBLING', 'LANGUAGE', 'MOTOR', 'RELATIONAL', 'SOCIAL', 'WM']

HERE = Path(__file__).resolve().parent
FITLAG_DIR = HERE.parent / '02_gof_fixed_lag' / 'output'
INDEP_DIR = HERE / 'output'

rows = []
for task in TASKS:
    d_fit = np.load(FITLAG_DIR / f'GoF_{task}_Ceffnorm[1]_Tau[{FIT_TAU}]_Freqs[subject]_{FIT_TAG}.npz', allow_pickle=True)
    fit_vals = d_fit['r_COVtau_sub']
    fit_median = float(np.nanmedian(fit_vals))

    d_indep = np.load(INDEP_DIR / f'independent_lag_{task}_Tau_[{FIT_TAU}]_{FIT_TAG}.npz', allow_pickle=True)
    indep_vals = d_indep['r_covtau_indep_sub']
    indep_median = float(np.nanmedian(indep_vals))

    rows.append({'task': task, f'Fit lag (tau={FIT_TAU})': fit_median, f'Independent lag (tau={INDEP_TAU})': indep_median})

df = pd.DataFrame(rows).set_index('task')

fig, ax = plt.subplots(1, 1, figsize=(4.5, 3.5))
im = ax.imshow(df.values, cmap='RdYlGn', vmin=0.0, vmax=1.0, aspect='auto', interpolation='nearest')
ax.set_xticks(range(len(df.columns)))
ax.set_xticklabels(df.columns, rotation=30, ha='right', fontsize=7)
ax.set_yticks(range(len(df.index)))
ax.set_yticklabels(df.index, fontsize=7)
ax.set_title(r'$r$ COV$_\tau$ (subject-level median)', fontsize=9)
for r in range(df.shape[0]):
    for c in range(df.shape[1]):
        val = df.values[r, c]
        tc = 'white' if (val < 0.35 or val > 0.75) else 'black'
        ax.text(c, r, f'{val:.3f}', ha='center', va='center', fontsize=7, color=tc)

fig.suptitle('GoF Summary — Fitting lag vs. independent lag', fontsize=11)
plt.tight_layout()
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

save_path = INDEP_DIR / f'comparison_heatmap_fitlag_vs_independent_Tau_[{FIT_TAU}]_{FIT_TAG}'
fig.savefig(str(save_path) + '.png', dpi=150, bbox_inches='tight')
fig.savefig(str(save_path) + '.pdf', dpi=150, bbox_inches='tight')
plt.show()
print(f'Saved: {save_path}.png / .pdf')
