"""W vs N3 decoding with subject-grouped folds (merge check, 2026-10-22).
# Result 2026-10-22: stratified 0.858 +- 0.167 (p=0.003); subject-grouped 0.840 +- 0.165 (p=0.001).

Same features/model as FDT_Neuro_LinHopf_WakeSleep_DK62/09_classification
(cmagdir_skew of I_inf^(var), StandardScaler + balanced logistic regression),
but folds keep both scans of a subject (12 subjects are in W and N3) together.
Usage: python3 tools/ws_decoding_grouped_cv.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import scipy.io
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, permutation_test_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", message="The groups parameter")
WS = Path(__file__).resolve().parents[2] / 'neuro_WakeSleep'
sys.path.insert(0, str(WS / 'src'))
from fdt.block_features import build_canonical_feature_vector  # noqa: E402
from fdt.config import FIT_TAG, FIT_TAU  # noqa: E402
from fdt.yeo7 import get_yeo7_network_names, load_yeo7_mapping  # noqa: E402

_, raw, _ = load_yeo7_mapping(csv_path=WS / 'dk62_labels_YEO7.csv')
names = get_yeo7_network_names()
idx = [np.asarray(raw[k], int) for k in sorted(raw, key=float)]

X, y, g = [], [], []
for task in ['W', 'N3']:
    m = scipy.io.loadmat(WS / 'FDT_Metrics_WakeSleep' / 'Subjects' /
                         f'Ivar_metrics_Subjects_{task}_Ceffnorm_[1]_Tau_[{FIT_TAU}]_Freqs_[subject]_{FIT_TAG}_dk62.mat')
    M = np.asarray(m['I_inf_var_matrix_sub'], float)
    sid = scipy.io.loadmat(WS / '00_TS_and_Hopf_parameters_WakeSleep_dk62/0_TS_raw_WakeSleep_dk62/'
                           f'TS_{task}_dk62_min200.mat')['subjects'].ravel()
    assert len(sid) == M.shape[0]
    for s in range(M.shape[0]):
        X.append(build_canonical_feature_vector(M[s], idx, names, 'cmagdir_skew'))
        y.append(task)
        g.append(int(sid[s]))
X, y, g = np.vstack(X), np.array(y), np.array(g)
print('samples', X.shape, 'shared subjects', len(set(g[y == 'W']) & set(g[y == 'N3'])))


def model():
    return Pipeline([('scaler', StandardScaler()),
                     ('clf', LogisticRegression(max_iter=5000, class_weight='balanced'))])


for label, splitter in [('stratified (as 09)', lambda r: StratifiedKFold(5, shuffle=True, random_state=r)),
                        ('subject-grouped', lambda r: StratifiedGroupKFold(5, shuffle=True, random_state=r))]:
    acc = []
    for r in range(20):
        for tr, te in splitter(42 + r).split(X, y, g):
            acc.append((model().fit(X[tr], y[tr]).predict(X[te]) == y[te]).mean())
    sc, perm, p = permutation_test_score(model(), X, y, groups=g, cv=splitter(42), n_permutations=1000,
                                         random_state=42, n_jobs=-1)
    print(f'{label:20s} acc {np.mean(acc):.3f} +- {np.std(acc):.3f}  (100 folds)  perm p = {p:.4f}')
