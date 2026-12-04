"""Does rho_brk carry information beyond the common mode (PC1 share)?

rho_brk is regressed on the PC1 share across the windows of the 1985 panel (OLS); the
residual is the part of rho_brk that co-movement does not explain.  Tests:
  1. variance explained by PC1 (R^2) in each panel, for levels and monthly changes;
  2. reproducibility: the 1985 regression is applied to the 2015 panel, and the residuals
     of the two panels are correlated over their 129 common windows.  Two panels with 17
     different equities agree on the residual only if it is a property of the market,
     not estimation noise;
  3. the residual in the crash windows of each episode (median, in units of the residual
     standard deviation over the record), structural vs exogenous descriptively.
Input: pc1_vs_rho.csv (crisis_checks.py).  Usage: python3 rho_beyond_pc1.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CRASH = {'Black Monday': (1987.7836, 1987.7973, 'structural'),
         'Dot-com': (2000.1913, 2002.7699, 'structural'),
         'GFC': (2007.7753, 2009.1836, 'structural'),
         'COVID-19': (2020.1366, 2020.2268, 'exogenous'),
         'Tariff 2025': (2025.1342, 2025.2658, 'exogenous')}


def main():
    d = pd.read_csv(HERE / 'pc1_vs_rho.csv')
    d['panel'] = d.panel.astype(str)
    a = {p: d[d.panel == p].reset_index(drop=True) for p in ('1985', '2015')}
    x, y = a['1985'].pc1_emp.to_numpy(), a['1985'].rho.to_numpy()
    b1, b0 = np.polyfit(x, y, 1)
    print(f'rho = {b0:.3f} {b1:+.3f} * PC1  (1985 panel OLS)')
    for p, g in a.items():
        g['resid'] = g.rho - (b0 + b1 * g.pc1_emp)
        r2 = 1 - g.resid.var() / g.rho.var()
        dr = np.diff(g.rho)
        dres = np.diff(g.resid)
        r2d = 1 - dres.var() / dr.var()
        print(f'[{p}] R^2 levels {r2:.2f}; R^2 monthly changes {r2d:.2f}; '
              f'resid SD {g.resid.std():.3f} (rho SD {g.rho.std():.3f})')
    t85, t15 = np.round(a['1985'].t, 4), np.round(a['2015'].t, 4)
    m85, m15 = np.isin(t85, t15), np.isin(t15, t85)
    r85, r15 = a['1985'].resid[m85].to_numpy(), a['2015'].resid[m15].to_numpy()
    print(f'residual agreement 1985 vs 2015 panel over {m85.sum()} common windows: '
          f'r = {np.corrcoef(r85, r15)[0, 1]:.2f}; monthly changes r = '
          f'{np.corrcoef(np.diff(r85), np.diff(r15))[0, 1]:.2f}')
    # same for PC1 itself and for rho, for reference
    print(f'  (rho itself r = {np.corrcoef(a["1985"].rho[m85], a["2015"].rho[m15])[0, 1]:.2f}; '
          f'PC1 r = {np.corrcoef(a["1985"].pc1_emp[m85], a["2015"].pc1_emp[m15])[0, 1]:.2f})')
    g = a['1985']
    sd = g.resid.std()
    rows = []
    for name, (s, e, origin) in CRASH.items():
        win = (g.t >= s) & (g.t <= e + 1)
        pre = (g.t >= s - 1) & (g.t < s)
        rows.append(dict(episode=name, origin=origin,
                         resid_pre_sd=g.resid[pre].median() / sd,
                         resid_crash_sd=g.resid[win].median() / sd,
                         resid_crash_max_sd=g.resid[win].max() / sd,
                         resid_crash_min_sd=g.resid[win].min() / sd))
    t = pd.DataFrame(rows)
    print(t.round(2).to_string(index=False))
    i = g.resid.idxmax()
    print(f'largest positive residual: {g.resid[i] / sd:.2f} SD at {g.t[i]:.2f}; '
          f'largest negative: {g.resid.min() / sd:.2f} SD at {g.t[g.resid.idxmin()]:.2f}')
    top = g.assign(z=g.resid / sd).sort_values('z')
    print('windows with |resid| > 2 SD:', ', '.join(f'{v:.2f}' for v in g.t[np.abs(g.resid / sd) > 2]))
    pd.concat(a.values()).to_csv(HERE / 'rho_resid.csv', index=False)


if __name__ == '__main__':
    main()
