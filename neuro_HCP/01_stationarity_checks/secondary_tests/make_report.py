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

summ = pd.read_csv(OUT_DIR / 'covariance_stability_summary.csv').set_index('task')
group = pd.read_csv(OUT_DIR / 'group_reliability.csv')

rep = Report('covariance_stability', OUT_DIR, title='Covariance stability (secondary tests, HCP DK62)',
             fit_config=False)
rep.text('Definitions of every column are in README.md (Tests). C0: zero-lag covariance; Ctau: lagged; '
         '(cens): burst-censored rerun.')
for stat in ('C0', 'Ctau'):
    cols = [c for c in summ.columns if c.endswith(f' {stat}') or c.endswith(f' {stat} (cens)')]
    rep.section(f'Per subject, summarised per task — {stat}')
    rep.table(summ[['T', 'minutes', '% subj with bursts', 'median % censored'] + cols], floatfmt='.3g')
rep.section('Group level')
rep.table(group.set_index(['task', 'data', 'stat']), floatfmt='.3f')
for stat in ('C0', 'Ctau'):
    for data in ('raw', 'censored'):
        f = OUT_DIR / f'group_between_tasks_{stat}_{data}.csv'
        if f.exists():
            rep.section(f'Between tasks, group {stat}, {data} (diagonal: group split-half r)', level=3)
            rep.table(pd.read_csv(f, index_col=0), floatfmt='.3f')
rep.section('Figures')
for stem, cap in [('convergence_beta_per_task', 'Convergence exponent beta per task, raw vs censored'),
                  ('split_half_per_task', 'Within-subject split-half r vs between-subject r'),
                  ('convergence_examples', 'Least-converging subjects per task'),
                  ('group_reliability', 'Group-level reliability'),
                  ('group_between_tasks', 'Between-task similarity of group C')]:
    if (OUT_DIR / f'{stem}.png').exists():
        rep.figure(f'{stem}.png', cap)
rep.write()
