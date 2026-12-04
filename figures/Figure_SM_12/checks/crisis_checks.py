"""Two cheap checks of the SM11/SM12 interpretations (no refit; saved window fits and
processed series only).

1. Common mode vs rho_brk: per window, the fraction of the total variance carried by the
   first principal component (PC1) of the equity correlation matrix, from the processed
   series of the window (empirical) and from V_inf of the fit (Gamma V + V Gamma^T = Q).
   Question: does rho_brk fall when PC1 rises, in the crash windows and over the record?
2. Composition and the COVID-19 amplitude: per-equity I_self(i) (diagonal of I_var) in
   the windows containing the COVID-19 crash, relative to that equity's median over the 12
   months before onset, in both panels; the five equities shared by the panels
   (MCD, KO, XOM, CVX, JNJ) are compared directly.  Also the contribution of each equity
   to I_tot^2 (row + column energy of I_var).

Usage: python3 crisis_checks.py   -> prints; writes pc1_vs_rho.csv, covid_equities.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_continuous_lyapunov
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from sm_style import MARKETS_DIR  # noqa: E402

RUN = 'Windows_[12]mo_Step_[1]mo_Preproc-[global]_OU-[mle]_Varorder-[None]_GD-[True]_MULTISTART-[True]'
DIRS = {p: MARKETS_DIR / 'Results_notebook_overlapping_windows_causal' / f'TICKERS_{p}_2_GICS' / RUN
        for p in ('1985', '2015')}
CRASH = {'Black Monday': (1987.7836, 1987.7973), 'Dot-com': (2000.1913, 2002.7699),
         'GFC': (2007.7753, 2009.1836), 'COVID-19': (2020.1366, 2020.2268),
         'Tariff 2025': (2025.1342, 2025.2658)}


def decimal_year(dates):
    d = pd.to_datetime(dates)
    n = np.where(d.is_leap_year, 366, 365)
    return d.year + (d.dayofyear - 1) / n


def pc1(C):
    sd = np.sqrt(np.diag(C))
    R = C / np.outer(sd, sd)
    w = np.linalg.eigvalsh(R)
    return w[-1] / w.sum()


def load(p):
    z = np.load(DIRS[p] / 'sliding_window_12mo_step1mo.npz', allow_pickle=True)
    x = np.load(DIRS[p] / 'financial_processed.npz', allow_pickle=True)
    return z, x


def check1(p):
    z, x = load(p)
    ty = decimal_year(x['dates'])
    X = x['X']
    t0, t1 = z['window_starts'], z['window_ends']
    r = z['gm_ratio_anti_sym']
    rho = r / (1 + r)
    pe, pm = [], []
    for k in range(len(t1)):
        m = (ty >= t0[k]) & (ty < t1[k])
        pe.append(pc1(np.cov(X[m].T)))
        V = solve_continuous_lyapunov(z['Gamma_arr'][k], z['Q_cov_arr'][k])
        pm.append(pc1(V))
    d = pd.DataFrame(dict(panel=p, t=t1, rho=rho, pc1_emp=pe, pc1_model=pm,
                          skew=z['gm_I_skew_rms'], tot=z['gm_I_total_rms']))
    print(f'\n[{p}] PC1 empirical vs model: r = {np.corrcoef(d.pc1_emp, d.pc1_model)[0, 1]:.3f}')
    print(f'  record median PC1 (emp) {d.pc1_emp.median():.2f}, range {d.pc1_emp.min():.2f}-{d.pc1_emp.max():.2f}')
    for col in ('pc1_emp', 'pc1_model'):
        s = spearmanr(d[col], d.rho)
        print(f'  Spearman({col}, rho_brk) over all windows = {s.statistic:.2f} (p={s.pvalue:.1g}; '
              'overlapping windows, p optimistic)')
    # month-to-month changes: less affected by the slow drifts shared by overlapping windows
    s = spearmanr(np.diff(d.pc1_emp), np.diff(d.rho))
    print(f'  Spearman of monthly changes dPC1 vs drho = {s.statistic:.2f}')
    for name, (a, b) in CRASH.items():
        pre = (d.t >= a - 1) & (d.t < a)
        win = (d.t >= a) & (d.t <= b + 1)
        if pre.sum() == 0 or win.sum() == 0:
            continue
        print(f'  {name:12s} PC1 pre {d.pc1_emp[pre].median():.2f} -> crash windows '
              f'{d.pc1_emp[win].median():.2f} (max {d.pc1_emp[win].max():.2f});  rho pre '
              f'{d.rho[pre].median():.2f} -> {d.rho[win].median():.2f}')
    return d


def check2():
    a, b = CRASH['COVID-19']
    rows = []
    for p in ('1985', '2015'):
        z, _ = load(p)
        t = z['window_ends']
        names = [str(n) for n in z['node_names']]
        pre = (t >= a - 1) & (t < a)
        win = (t >= a) & (t <= b + 1)
        Is = z['I_self_arr']
        Iv = z['I_var_arr']
        E = (Iv ** 2).sum(2) + (Iv ** 2).sum(1) - np.einsum('wii->wi', Iv) ** 2   # row+col energy
        for i, n in enumerate(names):
            rows.append(dict(panel=p, equity=n,
                             self_pre=np.median(np.abs(Is[pre, i])),
                             self_covid=np.median(np.abs(Is[win, i])),
                             energy_share_covid=np.median(E[win, i] / E[win].sum(1)),
                             energy_ratio=np.median(E[win, i]) / np.median(E[pre, i])))
    d = pd.DataFrame(rows)
    d['self_ratio'] = d.self_covid / d.self_pre
    print('\n[COVID-19] per-equity |I_self| ratio (crash windows / 12 months before), median over equities:')
    for p in ('1985', '2015'):
        g = d[d.panel == p]
        print(f'  {p}: median {g.self_ratio.median():.2f}, range {g.self_ratio.min():.2f}-{g.self_ratio.max():.2f}; '
              f'row+col energy ratio median {g.energy_ratio.median():.2f}')
    shared = ['MCD', 'KO', 'XOM', 'CVX', 'JNJ']
    print('  shared equities (self_ratio 1985 / 2015; energy_ratio 1985 / 2015):')
    for n in shared:
        r85 = d[(d.panel == '1985') & (d.equity == n)].iloc[0]
        r15 = d[(d.panel == '2015') & (d.equity == n)].iloc[0]
        print(f'    {n:5s} {r85.self_ratio:5.2f} / {r15.self_ratio:5.2f}   '
              f'{r85.energy_ratio:5.2f} / {r15.energy_ratio:5.2f}')
    for p in ('1985', '2015'):
        g = d[d.panel == p].sort_values('self_ratio', ascending=False)
        print(f'  {p} top 5 by I_self rise:', ', '.join(f'{r.equity} {r.self_ratio:.1f}' for r in g.head(5).itertuples()))
        print(f'  {p} bottom 5:', ', '.join(f'{r.equity} {r.self_ratio:.1f}' for r in g.tail(5).itertuples()))
    g15 = d[d.panel == '2015']
    nonshared = g15[~g15.equity.isin(shared)]
    print(f'  2015 non-shared median self_ratio {nonshared.self_ratio.median():.2f}; '
          f'2015 shared {g15[g15.equity.isin(shared)].self_ratio.median():.2f}; '
          f'1985 non-shared {d[(d.panel == "1985") & ~d.equity.isin(shared)].self_ratio.median():.2f}')
    return d


if __name__ == '__main__':
    d1 = pd.concat([check1('1985'), check1('2015')])
    d1.to_csv(HERE / 'pc1_vs_rho.csv', index=False)
    d2 = check2()
    d2.to_csv(HERE / 'covid_equities.csv', index=False)
