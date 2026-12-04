"""Stage 01 report, built from the saved outputs in Results_Stationarity/.

Run automatically by the last cell of Stationarity_Checks.ipynb, or by hand:
    python 01_stationarity_checks/make_report.py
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
OUT_DIR = HERE / 'Results_Stationarity'
TASKS = ['REST1', 'EMOTION', 'GAMBLING', 'LANGUAGE', 'MOTOR', 'RELATIONAL', 'SOCIAL', 'WM']

agg = pd.read_csv(OUT_DIR / 'stationarity_notebook_summary.csv')
cols = {'mean_adf_score': 'ADF', 'mean_ers_score': 'ERS', 'mean_kpss_score': 'KPSS',
        'mean_pp_score': 'PP', 'mean_stationarity_score': 'Consensus score',
        'frac_consensus_stationary': 'Frac. stationary (consensus)',
        'frac_high_confidence': 'Frac. high confidence'}
cols = {k: v for k, v in cols.items() if k in agg.columns}
per_task = agg.groupby('task')[list(cols)].mean().reindex(TASKS).rename(columns=cols)
n_sub = agg.groupby('task')['n_subjects'].max().reindex(TASKS)

worst = (agg.sort_values('frac_consensus_stationary')
            .groupby('task').head(3)
            .set_index(['task', 'Region'])[['frac_consensus_stationary', 'mean_stationarity_score']]
            .reindex(TASKS, level=0))

rep = Report('01_stationarity_checks', OUT_DIR, title='Stationarity checks (HCP, DK62)', fit_config=False,
             config={'alpha': 0.05, 'subjects': int(n_sub.max()), 'parcels': agg['Region'].nunique()})
rep.text('Scores are per-parcel test scores averaged over subjects, then over the 62 parcels. '
         'Consensus (stationarity_checks.py): stationary when at least 2 of ADF, ERS and PP reject '
         'the unit root; KPSS is reported but not part of the consensus.')
rep.section('Per task, averaged over parcels')
rep.table(per_task, floatfmt='.3f')
rep.section('Three parcels with the lowest consensus-stationary fraction, per task')
rep.table(worst, floatfmt='.3f')
rep.section('Figures')
for stem, cap in [('stationarity_heatmap_per_task', 'Mean score per test and task'),
                  ('stationarity_bar_per_task', 'Mean consensus score per task'),
                  ('stationarity_heatmap_ALL_TASKS', 'Per-parcel scores, all tasks'),
                  ('stationarity_profile_lines_ALL_TASKS', 'Per-parcel profile, one line per task')]:
    if (OUT_DIR / f'{stem}.png').exists():
        rep.figure(f'{stem}.png', cap)
rep.write()
