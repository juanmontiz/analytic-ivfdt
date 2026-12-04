"""Stage 09 report, built from output/<config>/classification_results.npz.

Run automatically by the last cell of 09_classification.ipynb, or by hand:
    python 09_classification/make_report.py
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

d = np.load(OUT_DIR / 'classification_results.npz', allow_pickle=True)
tasks = list(d['tasks'])
cm = d['cm_counts']
ps = d['perm_scores']

rep = Report('09_classification', OUT_DIR, title='Condition decoding from I_infty (W vs N3)',
             config={'features': f"{d['feature_mode']} ({int(d['n_features'])})", 'residualize': str(d['residualize']),
                     'CV': f"{int(d['n_folds'])}-fold x {int(d['n_repeats'])} repeats, seed {int(d['cv_seed'])}"})
rep.values({'samples': int(d['n_samples']), 'chance': 1 / len(tasks),
            'CV accuracy, mean over folds': float(d['cv_acc']), 'CV accuracy, SD over folds': float(d['cv_acc_sd']),
            'permutation test: accuracy (single CV)': float(d['perm_score']),
            'permutation null: mean': float(ps.mean()), 'permutation null: 95th percentile': float(np.percentile(ps, 95)),
            'permutation p': float(d['perm_p']), 'label permutations': int(d['n_perm'])}, floatfmt='.4g')
rep.section('Confusion matrix, counts summed over all folds')
rep.table(pd.DataFrame(cm, index=pd.Index(tasks, name='true'), columns=tasks))
rep.section('Confusion matrix, row-normalised')
rep.table(pd.DataFrame(cm / cm.sum(axis=1, keepdims=True), index=pd.Index(tasks, name='true'), columns=tasks),
          floatfmt='.3f')
rep.section('Per-fold accuracy')
fa = d['fold_acc']
rep.values({'folds': len(fa), 'min': float(fa.min()), 'median': float(np.median(fa)), 'max': float(fa.max())}, floatfmt='.3f')
rep.section('Figures')
for stem, cap in [('IVFDT_WakeSleep_classification_confusion_matrix_pct', 'Confusion matrix, % of true class'),
                  ('IVFDT_WakeSleep_classification_confusion_matrix', 'Confusion matrix, counts')]:
    if (OUT_DIR / f'{stem}.png').exists():
        rep.figure(f'{stem}.png', cap)
rep.write()
