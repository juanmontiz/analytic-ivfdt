"""Stage 05 report: global IV-FDT metrics and rho_brk per condition, W vs N3.

Same inputs and test as the global-metrics panel of 05_IV-FDT_metrics.ipynb:
variance-normalised global RMS from stage 04, and an unpaired Mann-Whitney U
test of N3 against W (the W and N3 files hold different subjects; README §3).
Run automatically by the last cell of the notebook, or by hand:
    python 05_IV-FDT_metrics/make_report.py
"""
import sys as _sys
from pathlib import Path as _Path

for _p in (_Path(__file__).resolve().parent, *_Path(__file__).resolve().parents):
    if (_p / 'src' / 'fdt').is_dir():
        _sys.path.insert(0, str(_p / 'src'))
        break

import numpy as np
import pandas as pd
import scipy.io

from fdt.config import FIT_TAG, FIT_TAU, PROJECT_ROOT
from fdt.pvalues import compute_p_value
from fdt.report import Report

TASKS = ['W', 'N3']
PREFIX = 'I_inf_var'
METRICS_DIR = PROJECT_ROOT / 'FDT_Metrics_WakeSleep' / 'Subjects'
OUT_DIR = PROJECT_ROOT / '05_IV-FDT_metrics' / 'output' / f'Ceff1_Tau{FIT_TAU}_subject_var'
PARTS = ['self', 'cross', 'tot', 'sym', 'skew']


def miqr(x):
    q = np.nanpercentile(x, [50, 25, 75])
    return f'{q[0]:.4g} [{q[1]:.4g}, {q[2]:.4g}]'


vals = {}
for t in TASKS:
    d = scipy.io.loadmat(str(METRICS_DIR / (
        f'Ivar_metrics_Subjects_{t}_Ceffnorm_[1]_Tau_[{FIT_TAU}]_Freqs_[subject]_{FIT_TAG}_dk62.mat')),
        variable_names=[f'{PREFIX}_global_{k}_RMS_sub' for k in PARTS])
    g = {f'{k} RMS': d[f'{PREFIX}_global_{k}_RMS_sub'].ravel() for k in PARTS}
    g['rho_brk'] = g['skew RMS'] / (g['skew RMS'] + g['sym RMS'])
    vals[t] = g

rows = []
for m in vals['W']:
    p, r = compute_p_value(vals['N3'][m], vals['W'][m], test_type='mannwhitney', return_effect_size=True)
    rows.append({'metric': m, 'W median [IQR]': miqr(vals['W'][m]), 'N3 median [IQR]': miqr(vals['N3'][m]),
                 'N3 - W (difference of medians)': np.median(vals['N3'][m]) - np.median(vals['W'][m]),
                 'Mann-Whitney p': p, 'rank-biserial r': r})

rep = Report('05_IV-FDT_metrics', OUT_DIR, title='IV-FDT metrics: global magnitude and order parameter')
rep.text(f"Variance-normalised IV-FDT, global RMS per subject; rho_brk = skew/(skew+sym). "
         f"n = {len(vals['W']['rho_brk'])} (W), {len(vals['N3']['rho_brk'])} (N3). Unpaired Mann-Whitney U, "
         f"N3 vs W (one comparison, so no multiple-testing correction applies).")
rep.section('Per condition and N3 vs W')
rep.table(pd.DataFrame(rows).set_index('metric'), floatfmt='.3g')
rep.section('Figures')
for stem, cap in [('IVFDT_WakeSleep_global_metrics_panel', 'Global RMS metrics and rho_brk per condition')]:
    if (OUT_DIR / f'{stem}.png').exists():
        rep.figure(f'{stem}.png', cap)
for t in TASKS:
    for kind, cap in (('block_matrices', 'block matrices, subject mean/median'), ('node_metrics', 'node metrics, subject mean')):
        if (OUT_DIR / f'IVFDT_WakeSleep_{kind}_{t}_mean.png').exists():
            rep.figure(f'IVFDT_WakeSleep_{kind}_{t}_mean.png', f'{t}: {cap}')
rep.write()
