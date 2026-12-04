"""Covariance-stability (secondary tests) report, built from Results/*.csv.

Run automatically by the last cell of Covariance_Stability_Checks.ipynb, or by hand:
    python 01_stationarity_checks/secondary_tests/make_report.py
"""
import sys as _sys
from pathlib import Path as _Path

for _p in (_Path(__file__).resolve().parent, *_Path(__file__).resolve().parents):
    if (_p / 'src' / 'fdt').is_dir():
        _sys.path.insert(0, str(_p / 'src'))
        break

import pandas as pd

from fdt.report import Report

HERE = _Path(__file__).resolve().parent
OUT_DIR = HERE / 'Results'

rep = Report('covariance_stability', OUT_DIR, title='Covariance stability (secondary tests, Wake/Sleep AAL90)',
             fit_config=False)
rep.text('Definitions of every column are in README.md (Tests). C0: zero-lag covariance; Ctau: lagged; '
         '_cens / (cens): burst-censored rerun.')
for name, heading, idx in [('group_summary', 'Per condition, summarised over subjects', ['task', 'stat']),
                           ('group_reliability', 'Group level', ['task', 'data', 'stat']),
                           ('group_W_vs_N3', 'W vs N3, group covariance', None),
                           ('convergence_per_subject', 'Convergence per subject', ['task', 'subject_idx']),
                           ('split_half_per_subject', 'Split-half per subject', ['task', 'subject_idx']),
                           ('censored_vs_uncensored_per_subject', 'Censored vs uncensored per subject', None)]:
    f = OUT_DIR / f'{name}.csv'
    if f.exists():
        df = pd.read_csv(f)
        rep.section(heading)
        rep.table(df.set_index(idx) if idx else df, floatfmt='.3g', index=bool(idx))
rep.section('Figures')
for f in sorted(OUT_DIR.glob('*.png')):
    rep.figure(f.name, f.stem.replace('_', ' '))
rep.write()
