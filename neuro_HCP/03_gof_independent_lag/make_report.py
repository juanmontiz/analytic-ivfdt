"""Stage 03 report, built from the saved npz files.

Compares, per subject, r_COVtau at the fitting lag (02_gof_fixed_lag) with
r_COVtau at the independent lag (this stage). Run as the last step of
run_stage.sh, or by hand:
    python 03_gof_independent_lag/make_report.py
"""
import sys as _sys
from pathlib import Path as _Path

for _p in (_Path(__file__).resolve().parent, *_Path(__file__).resolve().parents):
    if (_p / 'src' / 'fdt').is_dir():
        _sys.path.insert(0, str(_p / 'src'))
        break

import numpy as np
import pandas as pd

from fdt.config import FIT_TAG, FIT_TAU, INDEP_TAU
from fdt.report import Report

HERE = _Path(__file__).resolve().parent
OUT_DIR = HERE / 'output'
FITLAG_DIR = HERE.parent / '02_gof_fixed_lag' / 'output'
TASKS = ['REST1', 'EMOTION', 'GAMBLING', 'LANGUAGE', 'MOTOR', 'RELATIONAL', 'SOCIAL', 'WM']


def miqr(x):
    q = np.nanpercentile(x, [50, 25, 75])
    return f'{q[0]:.4f} [{q[1]:.4f}, {q[2]:.4f}]'


rows = []
for t in TASKS:
    fit = np.load(FITLAG_DIR / f'GoF_{t}_Ceffnorm[1]_Tau[{FIT_TAU}]_Freqs[subject]_{FIT_TAG}.npz')
    ind = np.load(OUT_DIR / f'independent_lag_{t}_Tau_[{FIT_TAU}]_{FIT_TAG}.npz')
    assert np.array_equal(fit['subject_id'], ind['subject_id']), f'{t}: subject order differs'
    a, b = fit['r_COVtau_sub'], ind['r_covtau_indep_sub']
    rows.append({'task': t, 'n': len(a),
                 f'r_COVtau, fit lag {FIT_TAU} (in-sample)': miqr(a),
                 f'r_COVtau, lag {INDEP_TAU} (held out)': miqr(b),
                 'median paired diff (held out - fit)': np.nanmedian(b - a),
                 'frac. subjects held out > fit': np.nanmean(b > a),
                 'min r, held out': np.nanmin(b)})

rep = Report('03_gof_independent_lag', OUT_DIR, title='Independent-lag goodness of fit')
rep.text(f'Per-subject Pearson r between empirical and model lagged covariance, full off-diagonal '
         f'(62x62, diagonal excluded). Model side analytic from the fitted parameters; the fit '
         f'targets lag {FIT_TAU} and never sees lag {INDEP_TAU}. Median [IQR] across subjects.')
rep.section('Per task')
rep.table(pd.DataFrame(rows).set_index('task'), floatfmt='.4f')
rep.section('Figures')
for stem, cap in [(f'comparison_heatmap_fitlag_vs_independent_Tau_[{FIT_TAU}]_{FIT_TAG}', 'Subject-median r, fit lag vs held-out lag'),
                  (f'comparison_violin_fitlag_vs_independent_Tau_[{FIT_TAU}]_{FIT_TAG}', 'Subject distributions, fit lag vs held-out lag')]:
    if (OUT_DIR / f'{stem}.png').exists():
        rep.figure(f'{stem}.png', cap)
rep.write()
