"""Main-text rho_brk statistics: cohort medians and REST1-vs-task tests.

rho_brk = ||I_skew|| / (||I_skew|| + ||I_sym||) per subject, from the
variance-normalised global RMS values saved by stage 04 (the same formula as
05_IV-FDT_metrics.ipynb). Each task is compared with REST1 by a paired
Wilcoxon signed-rank test (fdt.pvalues.compute_p_value, rank-biserial effect
size), with Benjamini-Hochberg correction across the seven comparisons.

Usage:
    python 05_IV-FDT_metrics/rho_brk_stats.py              # FIT_TAU from fdt.config
    FDT_FIT_TAU=2 python 05_IV-FDT_metrics/rho_brk_stats.py

Writes output/Ceff1_Tau{FIT_TAU}_subject_var/rho_brk_stats.md.
"""
import sys as _sys
from pathlib import Path as _Path

for _p in (_Path(__file__).resolve().parent, *_Path(__file__).resolve().parents):
    if (_p / 'src' / 'fdt').is_dir():
        _sys.path.insert(0, str(_p / 'src'))
        break

import numpy as np
import scipy.io
from statsmodels.stats.multitest import multipletests

from fdt.config import FIT_TAG, FIT_TAU, PROJECT_ROOT
from fdt.pvalues import compute_p_value

TASKS = ['REST1', 'EMOTION', 'GAMBLING', 'LANGUAGE', 'MOTOR', 'RELATIONAL', 'SOCIAL', 'WM']
METRICS_DIR = PROJECT_ROOT / 'FDT_Metrics_HCP' / 'Subjects'
OUT_DIR = PROJECT_ROOT / '05_IV-FDT_metrics' / 'output' / f'Ceff1_Tau{FIT_TAU}_subject_var'
OUT_DIR.mkdir(parents=True, exist_ok=True)

rho = {}
for t in TASKS:
    d = scipy.io.loadmat(str(METRICS_DIR / (
        f'Ivar_metrics_Subjects_{t}_Ceffnorm_[1]_Tau_[{FIT_TAU}]_Freqs_[subject]_{FIT_TAG}_dk62.mat')))
    skew = d['I_inf_var_global_skew_RMS_sub'].ravel()
    sym = d['I_inf_var_global_sym_RMS_sub'].ravel()
    rho[t] = skew / (skew + sym)

lines = [f'# rho_brk statistics (tau={FIT_TAU}, {FIT_TAG})', '',
         '| Task | n | median [IQR] |', '|---|---|---|']
for t in TASKS:
    q = np.percentile(rho[t], [50, 25, 75])
    lines.append(f'| {t} | {rho[t].size} | {q[0]:.4f} [{q[1]:.4f}, {q[2]:.4f}] |')

tests = [compute_p_value(rho['REST1'], rho[t], test_type='wilcoxon', return_effect_size=True)
         for t in TASKS[1:]]
p_fdr = multipletests([p for p, _ in tests], method='fdr_bh')[1]
lines += ['', '## Paired Wilcoxon vs REST1, BH-FDR across 7 tasks', '',
          '| Task | direction (task vs REST1) | median diff | rank-biserial r | p_FDR |',
          '|---|---|---|---|---|']
for t, (p, r), pf in zip(TASKS[1:], tests, p_fdr):
    md = np.median(rho[t] - rho['REST1'])
    lines.append(f'| {t} | {"increase" if md > 0 else "decrease"} | {md:+.4f} | {r:.2f} | {pf:.3g} |')

(OUT_DIR / 'rho_brk_stats.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
