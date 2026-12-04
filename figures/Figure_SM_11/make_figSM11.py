"""Supplementary Figure 11: goodness of fit and held-out validation of the market window fits;
1985 panel (left, used in Figs. 4-5) and 2015 panel (right, composition check).

  a,b  goodness of fit per window: Pearson r between empirical and model zero-lag
       covariance (FC) and lagged covariance at the fitting lags (1, 2 trading days) and
       at an independent lag (3 days) the fit did not use (4a_gof_primary_tier1.py)
  c,d  held-out validation (4e_window_validation.py): each window refitted on its first
       80 %, scored on the last 20 %: one-step R^2 and skill against persistence at
       horizons of 1 and 12 trading days (skill vs train mean ~ R^2, not drawn)
Values plotted at the window end time (12-month windows, 1-month step).

Data: sliding_window_12mo_step1mo.npz of each panel (FDT_Markets_OU_Sliding-Windows).
Usage: python3 make_figSM11.py [out_stem]  -> Figure_SM_11_A4.{pdf,svg,png}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sm_style import MARKETS_DIR, MMFigure, despine, plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RUN = 'Windows_[12]mo_Step_[1]mo_Preproc-[global]_OU-[mle]_Varorder-[None]_GD-[True]_MULTISTART-[True]'
NPZ = {p: MARKETS_DIR / 'Results_notebook_overlapping_windows_causal' / f'TICKERS_{p}_2_GICS' /
          RUN / 'sliding_window_12mo_step1mo.npz' for p in ('1985', '2015')}
FIG_H = 88.0
X0 = 17.0
W85, W15, GAP = 118.0, 33.0, 10.0      # panel widths (mm), ~ proportional to years covered
X15 = X0 + W85 + GAP
ROWS, H = [8.0, 49.0], 22.0
C_GOF = {'FC': 'black', 'lag 1': '#2171b5', 'lag 2': '#6baed6', 'lag 3': '#cb181d'}
C_VAL = {'R2': 'black', 'pers1': '#d95f02', 'pers12': '#7570b3'}


def load(p):
    z = np.load(NPZ[p], allow_pickle=True)
    hz = list(z['validation_requested_horizons'])
    return dict(t=z['window_ends'],
                rFC=z['gof_primary_r_FC'], rCOV=z['gof_primary_r_COVtau'],
                lags=list(z['gof_primary_tau_lags']), fit=list(z['gof_primary_fit_lags']),
                R2=z['validation_ou_r2_global'], s_train=z['validation_ou_skill_vs_train_mean'],
                s_p1=z['validation_horizon_skill'][:, hz.index(1)],
                s_p12=z['validation_horizon_skill'][:, hz.index(12)],
                status=z['validation_status'])


def time_axis(ax, t, years):
    ax.set_xlim(t.min() - 0.3, t.max() + 0.3)
    ax.set_xticks(years, [str(y) for y in years], rotation=45, ha='right',
                  rotation_mode='anchor')
    despine(ax)


def main(out_stem=None):
    D = {p: load(p) for p in NPZ}
    F = MMFigure(FIG_H)
    F.text(X0, 0.5, '1985 panel (22 equities, 489 windows)', fontsize=6.5, fontweight='bold')
    F.text(X15, 0.5, '2015 panel (129 windows)', fontsize=6.5, fontweight='bold')
    cols = [('1985', X0, W85, list(range(1990, 2030, 5)), 'ac'),
            ('2015', X15, W15, [2016, 2020, 2024], 'bd')]
    for p, x0, w, years, lets in cols:
        d = D[p]
        t = d['t']
        # goodness of fit
        ax2 = F.axes(x0, ROWS[0], w, H)
        ax2.plot(t, d['rFC'], color=C_GOF['FC'], lw=0.8)
        for i, lag in enumerate(d['lags']):
            ax2.plot(t, d['rCOV'][:, i], color=C_GOF[f'lag {lag}'],
                     lw=0.9 if lag not in d['fit'] else 0.7)
        ax2.set_ylim(0, 1.03)
        time_axis(ax2, t, years)
        # held-out validation
        ok = d['status'] == 'ok'
        ax3 = F.axes(x0, ROWS[1], w, H)
        ax3.axhline(0, color='0.5', lw=0.5, ls=(0, (2, 1.2)))
        for key, col in [('R2', 'R2'), ('s_p1', 'pers1'), ('s_p12', 'pers12')]:
            ax3.plot(t[ok], d[key][ok], color=C_VAL[col], lw=0.8 if key == 'R2' else 0.6)
        ax3.set_ylim(-1.0, 1.0)
        time_axis(ax3, t, years)
        for a, y, lab, letter in [(ax2, ROWS[0], 'r (empirical, model)', lets[0]),
                                  (ax3, ROWS[1], 'held-out R$^2$ / skill', lets[1])]:
            if p == '1985':
                a.set_ylabel(lab, labelpad=2)
                F.letter(1.0, y - 1, letter)
            else:
                a.set_yticklabels([])
                F.letter(X15 - 7, y - 1, letter)
    # legends as blocks under each row (skill vs train mean ~ R^2, not drawn; see caption)
    for y, handles, labels in [
            (ROWS[0], [C_GOF[k] for k in C_GOF], ['FC (lag 0)', 'lag 1 d (fit)', 'lag 2 d (fit)',
                                                  'lag 3 d (independent)']),
            (ROWS[1], [C_VAL[k] for k in C_VAL], ['one-step R$^2$',
                                                  'skill vs persistence, 1 d',
                                                  'skill vs persistence, 12 d'])]:
        lax = F.axes(X0, y + H + 10.0, 160, 3)
        lax.axis('off')
        lax.legend([plt.Line2D([], [], color=c, lw=1.0) for c in handles], labels,
                   loc='center left', ncol=4, handlelength=1.4, columnspacing=1.8,
                   borderaxespad=0)
    out = Path(out_stem) if out_stem else HERE / 'Figure_SM_11_A4'
    F.save(out)
    print('saved', out)
    rows = []
    for p, d in D.items():
        ok = d['status'] == 'ok'
        row = dict(panel=p, n_windows=len(d['t']),
                   rFC_median=np.nanmedian(d['rFC']),
                   **{f'rCOV_lag{l}_median': np.nanmedian(d['rCOV'][:, i]) for i, l in enumerate(d['lags'])},
                   rCOV_lag3_p5=np.nanpercentile(d['rCOV'][:, 2], 5),
                   rCOV_lag3_min=np.nanmin(d['rCOV'][:, 2]),
                   R2_median=np.nanmedian(d['R2'][ok]), R2_min=np.nanmin(d['R2'][ok]),
                   frac_skill_train_pos=np.mean(d['s_train'][ok] > 0),
                   frac_skill_p1_pos=np.mean(d['s_p1'][ok] > 0),
                   frac_skill_p12_pos=np.mean(d['s_p12'][ok] > 0),
                   skill_p12_median=np.nanmedian(d['s_p12'][ok]), n_ok=int(ok.sum()))
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(HERE / 'markets_validity_summary.csv', index=False)
    print(t.T.round(3).to_string())


if __name__ == '__main__':
    main(*sys.argv[1:])
