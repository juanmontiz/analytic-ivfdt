"""Stage 12 report, built from the CSVs written by analyse_tau_curve.py and
make_tau_figures.py (figures, `tables`).

Degradation rule (the criterion in analyse_tau_curve.py): a candidate lag is
degraded when r_FC drops significantly (paired t-test p<0.05) AND mse_FC rises,
both against the reference lag, on the same subjects.

    python 12_tau_sensitivity/make_report.py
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
OUT = HERE / 'output'
ALPHA = 0.05

rep = Report('12_tau_sensitivity', OUT, title='Choice of the fitting lag tau', fit_config=False,
             config={'reference tau': 2, 'fits': 'nstarts=10, loss=mse_norm, per-subject candidate fits'})
rep.text(f'Degraded: paired t-test on r_FC vs the reference lag p<{ALPHA:g} with a drop in r_FC, '
         f'and mse_FC higher than at the reference lag. 1 TR = 0.72 s.')

for f in sorted(OUT.glob('tau_redundancy_*.csv')):
    r = pd.read_csv(f).iloc[0]
    rep.section(f'Redundancy of COV_tau with FC at the reference lag ({r["task"]}, tau={int(r["tau"])}, group mean of {int(r["n_subjects"])} subjects)')
    rep.text('Off-diagonal entries. Residual = COV_tau minus its linear fit on FC; antisymmetric share = '
             '||antisym(residual)|| / ||residual||.')
    rep.values({k: v for k, v in r.items() if k not in ('task', 'tau', 'n_subjects')}, floatfmt='.4g')

for f in sorted(OUT.glob('tau_curve_*.csv')):
    task = f.stem.replace('tau_curve_', '')
    c = pd.read_csv(f)
    c['degraded'] = (c['p_r_FC'] < ALPHA) & (c['d_r_FC'] < 0) & (c['d_mse_FC_pct'] > 0)
    ok = c.loc[~c['degraded'], 'tau']
    rep.section(f'Full curve — {task} ({int(c["n_subjects"].max())} subjects)')
    rep.table(c.set_index('tau'), floatfmt='.4g')
    rep.values({'largest tau not degraded': int(ok.max()),
                'first degraded tau': int(c.loc[c['degraded'], 'tau'].min()) if c['degraded'].any() else 'none'})

if (OUT / 'tau_replication.csv').exists():
    r = pd.read_csv(OUT / 'tau_replication.csv')
    rep.section('Replication across tasks (vs tau=2)')
    rep.table(r.set_index(['task', 'tau']), floatfmt='.4g')
    by = r.groupby('tau')['degraded'].agg(['sum', 'count']).rename(columns={'sum': 'tasks degraded', 'count': 'tasks'})
    rep.table(by)

if (OUT / 'tau_fit_convergence.csv').exists():
    rep.section('Convergence of the candidate fits')
    rep.text('Optimizer iterations per subject summed over the 10 restarts (from the fit logs); '
             'group_final_loss: last finite value of the group fit\'s loss trace.')
    cv = pd.read_csv(OUT / 'tau_fit_convergence.csv')
    rep.table(cv.set_index(['task', 'tau']), floatfmt='.4g')
    for task, g in cv.groupby('task'):
        g = g.set_index('tau')
        if len(g) > 1:
            lo, hi = g.index.min(), g.index.max()
            rep.values({f'{task}: total iterations, tau={lo} / tau={hi}':
                        float(g.loc[lo, 'iterations_total'] / g.loc[hi, 'iterations_total'])}, floatfmt='.2f')

if (OUT / 'tau_sweep_empirical.csv').exists():
    rep.section('Empirical COV_tau sweep (preprocessed BOLD, no fit)')
    rep.table(pd.read_csv(OUT / 'tau_sweep_empirical.csv').set_index('tau'), floatfmt='.4g')

rep.section('Figures')
for stem, cap in [('tau_sweep_empirical', 'Empirical sweep: redundancy with FC, antisymmetric fraction, SNR'),
                  *[(f.stem, f'Criterion curve — {f.stem.replace("tau_curve_", "")}') for f in sorted(OUT.glob('tau_curve_*.png'))],
                  ('tau_replication', 'Criterion across tasks')]:
    if (OUT / f'{stem}.png').exists():
        rep.figure(f'{stem}.png', cap)
rep.write()
