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
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from fdt.config import FIT_TAU
from fdt.report import Report

HERE = _Path(__file__).resolve().parent
OUT_DIR = HERE / 'output' / f'Ceff1_Tau{FIT_TAU}_subject_var'

d = np.load(OUT_DIR / 'classification_results.npz', allow_pickle=True)
tasks = list(d['tasks'])
y_test, y_pred = d['y_test'], d['y_pred']
cm = confusion_matrix(y_test, y_pred, labels=tasks, normalize='true')
prec, rec, f1, n = precision_recall_fscore_support(y_test, y_pred, labels=tasks)

off = [(tasks[i], tasks[j], cm[i, j]) for i in range(len(tasks)) for j in range(len(tasks)) if i != j]
off = pd.DataFrame(sorted(off, key=lambda r: -r[2])[:8], columns=['true', 'predicted', 'fraction of true class'])

rep = Report('09_classification', OUT_DIR, title='Task decoding from I_infty',
             config={'features': f"{d['feature_mode']} ({int(d['n_features'])})", 'residualize': str(d['residualize'])})
rep.values({'held-out accuracy': float(d['accuracy']), 'chance': 1 / len(tasks),
            'train / test subjects': f"{len(d['train_subjects'])} / {len(d['test_subjects'])}",
            'test samples': len(y_test)})
rep.section('Per class')
rep.table(pd.DataFrame({'recall': rec, 'precision': prec, 'F1': f1, 'n': n}, index=tasks), floatfmt='.3f')
rep.section('Confusion matrix (row-normalised)')
rep.table(pd.DataFrame(cm, index=pd.Index(tasks, name='true'), columns=tasks), floatfmt='.3f')
rep.section('Largest off-diagonal entries')
rep.table(off, floatfmt='.3f', index=False)
rep.section('Figures')
for stem, cap in [('IVFDT_HCP_classification_confusion_matrix_pct', 'Confusion matrix, % of true class'),
                  ('IVFDT_HCP_classification_confusion_matrix', 'Confusion matrix, counts')]:
    if (OUT_DIR / f'{stem}.png').exists():
        rep.figure(f'{stem}.png', cap)
rep.write()
