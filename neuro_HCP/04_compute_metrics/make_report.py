"""Stage 04 report, built from the saved FDT_Metrics_HCP/Subjects/*.mat files.

Run automatically by the last cell of 04_compute_metrics.ipynb, or by hand:
    python 04_compute_metrics/make_report.py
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
from fdt.report import Report

TASKS = ['REST1', 'EMOTION', 'GAMBLING', 'LANGUAGE', 'MOTOR', 'RELATIONAL', 'SOCIAL', 'WM']
METRICS_DIR = PROJECT_ROOT / 'FDT_Metrics_HCP' / 'Subjects'
OUT_DIR = PROJECT_ROOT / '04_compute_metrics' / 'output' / f'Ceff1_Tau{FIT_TAU}_subject'
PARTS = ['self', 'cross', 'tot', 'sym', 'skew']


def miqr(x):
    q = np.nanpercentile(x, [50, 25, 75])
    return f'{q[0]:.4g} [{q[1]:.4g}, {q[2]:.4g}]'


tables = {'var': [], 'raw': []}
checks = []
for t in TASKS:
    f = METRICS_DIR / f'Ivar_metrics_Subjects_{t}_Ceffnorm_[1]_Tau_[{FIT_TAU}]_Freqs_[subject]_{FIT_TAG}_dk62.mat'
    d = scipy.io.loadmat(str(f), variable_names=[f'{pre}_global_{k}_RMS_sub' for pre in ('I_inf_var', 'I_inf')
                                                   for k in PARTS] + ['subject_id', 'I_inf_var_matrix_sub'])
    n = d['subject_id'].size
    for kind, pre in (('var', 'I_inf_var'), ('raw', 'I_inf')):
        g = {k: d[f'{pre}_global_{k}_RMS_sub'].ravel() for k in PARTS}
        row = {'task': t, 'n': n, **{f'{k} RMS': miqr(g[k]) for k in PARTS}}
        row['rho_brk'] = miqr(g['skew'] / (g['skew'] + g['sym']))
        tables[kind].append(row)
    M = d['I_inf_var_matrix_sub']
    checks.append({'task': t, 'subjects': n, 'file': f.name,
                   'non-finite global values': int(sum((~np.isfinite(d[f'I_inf_var_global_{k}_RMS_sub'])).sum() for k in PARTS)),
                   'non-finite matrix entries': int((~np.isfinite(M)).sum())})

rep = Report('04_compute_metrics', OUT_DIR, title='IV-FDT metrics per subject')
rep.text('Global RMS of the IV-FDT matrix (x-block, 62 parcels) per subject; rho_brk = skew/(skew+sym). '
         'Median [IQR] across subjects.')
rep.section('Inputs and completeness')
rep.table(pd.DataFrame(checks).set_index('task'))
rep.section('Variance-normalised IV-FDT, global RMS')
rep.table(pd.DataFrame(tables['var']).set_index('task'))
rep.section('Raw IV-FDT, global RMS')
rep.table(pd.DataFrame(tables['raw']).set_index('task'))
rep.write()
