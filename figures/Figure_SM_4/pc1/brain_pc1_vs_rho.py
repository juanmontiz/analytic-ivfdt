"""Supplementary Fig. 4f-h input: is brain rho_brk driven by the common mode?

Market rho_brk is ~80 % explained by the PC1 variance share of the equity correlation
matrix (Figure_SM_12/checks/rho_beyond_pc1.py).  Same test for the brain:
  per subject, PC1 share = largest eigenvalue / N of the 62 x 62 correlation matrix of the
  preprocessed DK62 series used in the fit (9:-10 edge trim, as the fit); rho_brk =
  skew / (skew + sym) RMS of I_var, from the saved metrics (as rho_brk_stats.py).
Reports, per condition: Spearman(PC1, rho) across subjects; pooled over conditions;
whether the condition medians of rho follow those of PC1; and whether the REST1-vs-task
differences in rho survive after removing the PC1 dependence (OLS on PC1 pooled within
HCP, residual compared by paired Wilcoxon).
No refit; no new preprocessing.  Usage: python3 brain_pc1_vs_rho.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HCP = ROOT / 'neuro_HCP'
WS = ROOT / 'neuro_WakeSleep'
TASKS = ['REST1', 'LANGUAGE', 'RELATIONAL', 'WM', 'EMOTION', 'GAMBLING', 'MOTOR', 'SOCIAL']
TAG = 'nstarts_[10]_loss_[mse_norm]_dk62'


def pc1_share(ts):
    """ts (N, T) -> PC1 variance share of the correlation matrix, after the fit's trim."""
    x = ts[:, 9:-10]
    R = np.corrcoef(x)
    w = np.linalg.eigvalsh(R)
    return w[-1] / w.sum()


def rho_from(mat):
    d = sio.loadmat(str(mat))
    skew = d['I_inf_var_global_skew_RMS_sub'].ravel()
    sym = d['I_inf_var_global_sym_RMS_sub'].ravel()
    ids = d['subject_id'].ravel() if 'subject_id' in d else None
    return skew / (skew + sym), ids


def hcp():
    rows = []
    for t in TASKS:
        rho, ids = rho_from(HCP / 'FDT_Metrics_HCP' / 'Subjects' /
                            f'Ivar_metrics_Subjects_{t}_Ceffnorm_[1]_Tau_[3]_Freqs_[subject]_{TAG}.mat')
        ts = sio.loadmat(str(HCP / '03_gof_independent_lag' / 'HCP_dk62_TS_prepro' /
                             f'TS_prepro_{t}_dk62.mat'))
        assert np.array_equal(ts['subject_ids'].ravel(), ids), t
        X = ts['ts_task_prepro']
        for s in range(len(ids)):
            rows.append(dict(dataset='HCP', cond=t, subject=int(ids[s]), rho=rho[s],
                             pc1=pc1_share(np.asarray(X[s], float))))
        print(t, 'done')
    return pd.DataFrame(rows)


def ws():
    rows = []
    for st in ('W', 'N3'):
        mdir = WS / 'FDT_Metrics_WakeSleep' / 'Subjects'
        f = [p for p in mdir.iterdir() if f'Subjects_{st}_' in p.name and 'Tau_[1]' in p.name][0]
        rho, _ = rho_from(f)
        cell = sio.loadmat(str(WS / '00_TS_and_Hopf_parameters_WakeSleep_dk62' /
                               '1_Freqs_Python_WakeSleep_dk62' / f'TS_prepro_{st}_dk62.mat'))['ts_task_prepro']
        assert cell.shape[1] == rho.size, st
        for s in range(rho.size):
            rows.append(dict(dataset='WS', cond=st, subject=s, rho=rho[s],
                             pc1=pc1_share(np.asarray(cell[0, s], float))))
    return pd.DataFrame(rows)


def report(d):
    out = []
    print('\nPer condition: median PC1, median rho, Spearman(PC1, rho) across subjects')
    for (ds, c), g in d.groupby(['dataset', 'cond'], sort=False):
        s = spearmanr(g.pc1, g.rho)
        out.append(dict(dataset=ds, cond=c, n=len(g), pc1_med=g.pc1.median(),
                        rho_med=g.rho.median(), spearman=s.statistic, p=s.pvalue,
                        r2_lin=np.corrcoef(g.pc1, g.rho)[0, 1] ** 2))
    o = pd.DataFrame(out)
    print(o.round(3).to_string(index=False))
    h = d[d.dataset == 'HCP']
    s = spearmanr(h.pc1, h.rho)
    print(f'\nHCP pooled over conditions: Spearman {s.statistic:.2f}, linear R^2 '
          f'{np.corrcoef(h.pc1, h.rho)[0, 1] ** 2:.2f}')
    oh = o[o.dataset == 'HCP']
    print(f'HCP condition medians: Spearman(PC1_med, rho_med) over 8 conditions = '
          f'{spearmanr(oh.pc1_med, oh.rho_med).statistic:.2f}')
    # REST1-vs-task differences before/after removing the pooled PC1 dependence
    b1, b0 = np.polyfit(h.pc1, h.rho, 1)
    h = h.assign(res=h.rho - (b0 + b1 * h.pc1))
    print(f'\nREST1 vs task (paired over subjects), median difference rho / residual; rho = '
          f'{b0:.3f} {b1:+.3f} PC1')
    r = h[h.cond == 'REST1'].set_index('subject')
    for t in TASKS[1:]:
        g = h[h.cond == t].set_index('subject').loc[r.index]
        p_rho = wilcoxon(g.rho, r.rho).pvalue
        p_res = wilcoxon(g.res, r.res).pvalue
        print(f'  {t:10s} d_rho {np.median(g.rho - r.rho):+.4f} (p {p_rho:.1g})   '
              f'd_resid {np.median(g.res - r.res):+.4f} (p {p_res:.1g})   '
              f'd_PC1 {np.median(g.pc1 - r.pc1):+.3f}')
    w = d[d.dataset == 'WS']
    s = spearmanr(w.pc1, w.rho)
    print(f'\nW+N3 pooled: Spearman {s.statistic:.2f} (n={len(w)})')
    o.to_csv(HERE / 'brain_pc1_vs_rho_summary.csv', index=False)


if __name__ == '__main__':
    d = pd.concat([hcp(), ws()], ignore_index=True)
    d.to_csv(HERE / 'brain_pc1_vs_rho_subjects.csv', index=False)
    report(d)
