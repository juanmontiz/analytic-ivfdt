"""Goodness-of-fit table for Supplementary Fig. 2 (all conditions, subject level).

Per condition: median [IQR] over subjects of
  r_FC, r_C(tau) at the fitting lag, r_C(tau') at the held-out lag   (as in the figure)
  spread ratio = sd(model entries) / sd(empirical entries), off-diagonal, FC and C(tau)
The spread ratio quantifies the compression of the model range seen in panel e
(Pearson r ignores it).

Writes gof_table.csv and gof_table_rows.tex (rows for the page table).
Usage: python3 gof_table.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sm_style import HCP_DIR, HCP_TASKS, WS_DIR, WS_STATES  # noqa: E402

HERE = Path(__file__).resolve().parent
TAG = 'nstarts_[10]_loss_[mse_norm]'
SETS = [('hcp', HCP_DIR, 'Hopf_params_subjects_dk62', 3, HCP_TASKS),
        ('ws', WS_DIR, 'Hopf_params_subjects_WakeSleep', 1, WS_STATES)]
OD = ~np.eye(62, dtype=bool)


def q(v):
    return np.nanpercentile(v, [50, 25, 75])


rows = []
for ds, root, sub, tau, conds in SETS:
    for c in conds:
        g = np.load(root / '02_gof_fixed_lag' / 'output' /
                    f'GoF_{c}_Ceffnorm[1]_Tau[{tau}]_Freqs[subject]_{TAG}.npz')
        ind = np.load(root / '03_gof_independent_lag' / 'output' /
                      f'independent_lag_{c}_Tau_[{tau}]_{TAG}.npz')
        m = sio.loadmat(root / sub / f'Hopf_Params_Subjects_{c}_Ceffnorm_[1]_Tau_[{tau}]'
                                     f'_Freqs_[subject]_{TAG}_dk62.mat')
        spread = {}
        for name, e, s in [('FC', 'FCemp_sub', 'FCsim_sub'),
                           ('Ctau', 'COVtauemp_sub', 'COVtausim_sub')]:
            E, S = m[e][:, OD].astype(float), m[s][:, OD].astype(float)
            spread[name] = S.std(1) / E.std(1)
        row = dict(condition=c, n=len(g['r_FC_sub']), tau_fit=tau, tau_indep=int(ind['tau_indep']))
        for name, v in [('r_FC', g['r_FC_sub']), ('r_Ctau_fit', g['r_COVtau_sub']),
                        ('r_Ctau_heldout', ind['r_covtau_indep_sub']),
                        ('spread_FC', spread['FC']), ('spread_Ctau', spread['Ctau'])]:
            row[f'{name}_median'], row[f'{name}_q25'], row[f'{name}_q75'] = q(v)
        rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(HERE / 'gof_table.csv', index=False)
fmt = lambda r, k: f"{r[k + '_median']:.2f} [{r[k + '_q25']:.2f}, {r[k + '_q75']:.2f}]"
with open(HERE / 'gof_table_rows.tex', 'w') as f:
    for _, r in df.iterrows():
        f.write(f"{r.condition} & {r.n} & {fmt(r, 'r_FC')} & {fmt(r, 'r_Ctau_fit')} & "
                f"{fmt(r, 'r_Ctau_heldout')} & {r.spread_FC_median:.2f} & "
                f"{r.spread_Ctau_median:.2f} \\\\\n")
    f.write('\\hline\n')
print(df[['condition', 'r_FC_median', 'r_Ctau_fit_median', 'r_Ctau_heldout_median',
          'spread_FC_median', 'spread_Ctau_median']].round(3).to_string(index=False))
