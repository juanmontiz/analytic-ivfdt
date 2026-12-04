"""Stage 06 report: null vs real for every task that has results, one table.

Built from the *_arrays.npz files written by compute_null_ratios_full.py.
Run as the last step of run_null_tau3.sh, or by hand:
    python 3_null_distribution/make_report.py --null-nstarts 10 [--n-subjects 100]
"""
import argparse
import sys as _sys
from pathlib import Path as _Path

for _p in (_Path(__file__).resolve().parent, *_Path(__file__).resolve().parents):
    if (_p / 'src' / 'fdt').is_dir():
        _sys.path.insert(0, str(_p / 'src'))
        break
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # null_subset.py

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from fdt.config import FIT_TAU
from fdt.report import Report
from null_subset import subset_dir_name

TASKS = ['REST1', 'EMOTION', 'GAMBLING', 'LANGUAGE', 'MOTOR', 'RELATIONAL', 'SOCIAL', 'WM']
OUTPUT_DIR = _Path(__file__).resolve().parent / 'output'

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--null-nstarts', type=int, default=1)
ap.add_argument('--n-subjects', type=int, default=None)
args = ap.parse_args()

out_dir = OUTPUT_DIR if args.n_subjects is None else OUTPUT_DIR / subset_dir_name(args.n_subjects)
suffix = '' if args.null_nstarts == 1 else f'_nullnstarts_[{args.null_nstarts}]'

rows, figs = [], []
for t in TASKS:
    f = out_dir / f'null_vs_real_{t}_FULL_Tau_[{FIT_TAU}]{suffix}_arrays.npz'
    if not f.exists():
        continue
    d = np.load(f, allow_pickle=True)
    real, null, null_dm = d['real_ratios'], d['null_ratios'], d['null_ratios_dmatched']
    real_paired = real[d['sids']]
    U1, p1 = mannwhitneyu(null, real, alternative='less')
    U2, p2 = mannwhitneyu(null_dm, real, alternative='less')
    rows.append({'task': t, 'n null': len(null), 'n real': len(real),
                 'real ratio median': np.median(real), 'null ratio median': np.median(null),
                 'raw p': p1, 'raw AUC': 1 - U1 / (len(null) * len(real)),
                 'dm p': p2, 'dm AUC': 1 - U2 / (len(null_dm) * len(real)),
                 'paired frac. null < own real': np.mean(null_dm < real_paired),
                 'null/real sym_RMS (paired median)': np.median(d['null_sym'] / d['real_sym'][d['sids']])})
    fig = f.name.replace('_arrays.npz', '_figure.png')
    if (out_dir / fig).exists():
        figs.append((fig, t))

df = pd.DataFrame(rows).set_index('task')
rep = Report('06_null_distribution', out_dir, title='Null model: symmetrised Ceff, resimulated and refitted',
             config={'null nstarts': args.null_nstarts,
                     'subjects': 'full cohort' if args.n_subjects is None else f'seeded subset N={args.n_subjects}'})
rep.text('ratio = I_skew_RMS / I_sym_RMS per subject. raw: null ratio vs real ratio. dm (denominator-matched): '
         'null skew_RMS / the same subject\'s real sym_RMS vs real ratio. One-sided Mann-Whitney (null < real); '
         'AUC = P(real > null).')
rep.section('Per task')
rep.table(df, floatfmt='.3g')
if len(df) >= 3:
    rs = spearmanr(df['real ratio median'], df['dm AUC'])
    rep.values({'Spearman(real ratio median, dm AUC) across tasks': f'{rs.statistic:.2f} (p={rs.pvalue:.2g}, n={len(df)})'})
rep.section('Figures')
for fig, t in figs:
    rep.figure(fig, t)
rep.write()
