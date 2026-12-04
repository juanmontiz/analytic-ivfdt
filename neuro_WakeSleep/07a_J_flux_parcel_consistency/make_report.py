"""Stage 07a report, built from the saved npz and homogeneity CSV.

Run automatically by the last cell of 07a_J_flux_parcel_consistency_check.ipynb,
or by hand:
    python 07a_J_flux_parcel_consistency/make_report.py
"""
import sys as _sys
from pathlib import Path as _Path

for _p in (_Path(__file__).resolve().parent, *_Path(__file__).resolve().parents):
    if (_p / 'src' / 'fdt').is_dir():
        _sys.path.insert(0, str(_p / 'src'))
        break

import numpy as np
import pandas as pd

from fdt.config import FIT_TAU
from fdt.report import Report

HERE = _Path(__file__).resolve().parent
OUT_DIR = HERE / 'output' / f'Ceff1_Tau{FIT_TAU}_subject_var'
ALPHA = 0.05

d = np.load(OUT_DIR / 'IVFDT_WakeSleep_J_flux_parcel_consistency.npz', allow_pickle=True)
homog = pd.read_csv(OUT_DIR / 'IVFDT_WakeSleep_J_flux_parcel_block_homogeneity.csv')
tasks = list(d['tasks'])
K = len(d['rsn_names'])
N = d[f'{tasks[0]}__parcel_median'].shape[0]
iu_b, iu_p = np.triu_indices(K, 1), np.triu_indices(N, 1)

rows = []
for t in tasks:
    h = homog[homog['task'] == t]
    rows.append({'task': t,
                 f'block pairs p<{ALPHA:g} (of {len(iu_b[0])})': int((d[f'{t}__block_pvalue'][iu_b] < ALPHA).sum()),
                 f'parcel pairs raw p<{ALPHA:g} (of {len(iu_p[0])})': int((d[f'{t}__parcel_pvalue_raw'][iu_p] < ALPHA).sum()),
                 f'parcel pairs FDR p<{ALPHA:g}': int((d[f'{t}__parcel_pvalue_fdr'][iu_p] < ALPHA).sum()),
                 'sig. block pairs, median frac. parcel pairs FDR-sig same sign': h['fdr_sig_same'].median(),
                 'sig. block pairs, median sign agreement': h['sign_agree'].median(),
                 'sig. block pairs, median frac. raw-sig same sign': h['raw_sig_same'].median(),
                 'sig. block pairs, median frac. not raw-sig opposite sign': (1 - h['raw_sig_opp']).median()})

rep = Report('07a_J_flux_parcel_consistency', OUT_DIR, title='Parcel-level consistency of the block flux')
rep.text('For each significant YEO7 block pair, the fraction of its parcel pairs whose own sign-flip test '
         'agrees with the block direction. In the per-task table every column reads high = homogeneous '
         'block; the last one is 1 - raw_sig_opp, the fraction of parcel pairs NOT significantly against the '
         'block (chance 0.975). Chance levels: sign agreement 0.50; raw_sig_same and raw_sig_opp '
         '(per-pair table) 0.025 each.')
rep.section('Per task')
rep.table(pd.DataFrame(rows).set_index('task'), floatfmt='.3f')
# Significant region pairs with vs against the block, pooled over each task's significant block pairs.
# Counts rather than per-block fractions: at 15 subjects most blocks hold only 0-7 opposite-sign pairs.
homog = homog.assign(n_raw_sig_same=(homog['raw_sig_same'] * homog['n_parcel_pairs']).round().astype(int),
                     n_raw_sig_opp=(homog['raw_sig_opp'] * homog['n_parcel_pairs']).round().astype(int))
counts = homog.groupby('task', sort=False)[['n_parcel_pairs', 'n_raw_sig_same', 'n_raw_sig_opp']].sum()
counts['frac. same'] = counts['n_raw_sig_same'] / counts['n_parcel_pairs']
counts['frac. opposite'] = counts['n_raw_sig_opp'] / counts['n_parcel_pairs']
counts['same : opposite'] = counts['n_raw_sig_same'] / counts['n_raw_sig_opp']
rep.section('Significant region pairs with vs against the block')
rep.text(f'Region pairs with raw p<{ALPHA:g}, split by whether their median has the block sign, summed over '
         'the significant block pairs of each condition. Uncorrected and descriptive; chance level '
         f'{ALPHA / 2:g} for each fraction.')
rep.table(counts.rename(columns={'n_parcel_pairs': 'region pairs in sig. blocks',
                                 'n_raw_sig_same': f'raw p<{ALPHA:g}, same sign',
                                 'n_raw_sig_opp': f'raw p<{ALPHA:g}, opposite sign'}), floatfmt='.3f')
rep.section('Per significant block pair')
rep.table(homog.set_index(['task', 'edge']), floatfmt='.3f')
rep.section('Figures')
if (OUT_DIR / 'IVFDT_WakeSleep_J_flux_parcel_block_homogeneity.png').exists():
    rep.figure('IVFDT_WakeSleep_J_flux_parcel_block_homogeneity.png', 'Parcel-level agreement per task')
rep.write()
