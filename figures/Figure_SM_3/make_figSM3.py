"""Supplementary Figure 3: choice of the fitting lag tau (HCP).

  a-c  empirical, no fit (REST1, 60 subjects): correlation between FC and the lagged
       covariance C(tau); antisymmetric fraction ||A||/||S|| of C(tau); antisymmetric
       signal-to-noise against a per-parcel circular-shift null
  d-f  fits (200 subjects per task, paired against tau = 2 of the same task):
       relative change of rho_brk, change of r_FC and relative change of mse_FC;
       x = degraded (paired t-test p < 0.05 for a drop of r_FC AND mse_FC increases)

Data (already computed): FDT_Neuro_LinHopf_HCP_DK62/12_tau_sensitivity/output/
  tau_sweep_empirical.csv, tau_curve_REST1.csv, tau_replication.csv
Usage: python3 make_figSM3.py [out_stem]  -> Figure_SM_3_A4.{pdf,svg,png}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sm_style import COLORS, HCP_DIR, HCP_SHORT, MMFigure, despine, plt  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT12 = HCP_DIR / '12_tau_sensitivity' / 'output'
TR = 0.72
TAU_SEL = 3
TASKS = ['REST1', 'WM', 'RELATIONAL']
STYLE = {'REST1': ('o', '-'), 'WM': ('s', (0, (3, 1.2))), 'RELATIONAL': ('^', (0, (1, 1)))}
FIG_H = 86.0
X0, PW, GAP = 13.0, 44.0, 15.0           # left edge, panel width, gap (mm)
ROW1, ROW2, PH = 6.0, 47.0, 25.0


def load():
    sweep = pd.read_csv(OUT12 / 'tau_sweep_empirical.csv')
    curve = pd.read_csv(OUT12 / 'tau_curve_REST1.csv')
    rep = pd.read_csv(OUT12 / 'tau_replication.csv')
    fits = {}
    # REST1: full curve tau = 2..6; degraded by the same rule as the replication
    deg = (curve.p_r_FC < 0.05) & (curve.d_r_FC < 0) & (curve.d_mse_FC_pct > 0)
    fits['REST1'] = pd.DataFrame(dict(tau=curve.tau, d_rho=curve.d_rho_pct,
                                      d_rfc=curve.d_r_FC, d_mse=curve.d_mse_FC_pct,
                                      degraded=deg.fillna(False)))
    for t in ['WM', 'RELATIONAL']:
        r = rep[rep.task == t]
        fits[t] = pd.concat([pd.DataFrame(dict(tau=[2], d_rho=[0.0], d_rfc=[0.0],
                                               d_mse=[0.0], degraded=[False])),
                             pd.DataFrame(dict(tau=r.tau, d_rho=r.d_rho_pct, d_rfc=r.d_r_FC,
                                               d_mse=r.d_mse_FC_pct, degraded=r.degraded))])
    # consistency: REST1 rows of the replication table equal the curve (curve CSV rounds
    # d_rho to 2 decimals)
    rr = rep[rep.task == 'REST1'].set_index('tau')
    for tau in rr.index:
        c = fits['REST1'].set_index('tau').loc[tau]
        assert abs(c.d_rho - rr.loc[tau, 'd_rho_pct']) < 0.01 and \
            bool(c.degraded) == bool(rr.loc[tau, 'degraded']), tau
    return sweep, fits


def mark_selected(ax):
    ax.axvline(TAU_SEL * TR, color='0.75', lw=2.2, zorder=0)


def main(out_stem=None):
    sweep, fits = load()
    F = MMFigure(FIG_H)
    xs = [X0 + k * (PW + GAP) for k in range(3)]

    # a-c empirical sweep
    lag = sweep.lag_s.to_numpy()
    col = COLORS['REST1'][:3]
    dark = tuple(np.array(col) * 0.7)
    for k, (key, ylab, ref) in enumerate([
            ('corr_FC_COVtau', 'r (FC, C(τ))', 0.0),
            ('antisym_frac_A_over_S', '‖A‖ / ‖S‖ of C(τ)', None),
            ('antisym_SNR', 'antisymmetric SNR', 1.0)]):
        ax = F.axes(xs[k], ROW1, PW, PH)
        mark_selected(ax)
        if ref is not None:
            ax.axhline(ref, color='0.5', lw=0.4, ls=(0, (2, 1.2)))
        ax.plot(lag, sweep[key], color=dark, lw=0.9, marker='o', ms=2.2, zorder=3)
        ax.set_xlabel('lag (s)', labelpad=1)
        ax.set_ylabel(ylab, labelpad=2)
        ax.set_xlim(0, 15.5)
        despine(ax)
        F.letter(xs[k] - 11, ROW1 - 2, 'abc'[k])

    # d-f fits
    for k, (key, ylab, ref) in enumerate([
            ('d_rho', 'Δρ$_{brk}$ vs τ = 2 (%)', 0.0),
            ('d_rfc', 'Δr$_{FC}$ vs τ = 2', 0.0),
            ('d_mse', 'Δmse$_{FC}$ vs τ = 2 (%)', 0.0)]):
        ax = F.axes(xs[k], ROW2, PW, PH)
        mark_selected(ax)
        ax.axhline(ref, color='0.5', lw=0.4)
        for t in TASKS:
            f = fits[t]
            x = f.tau.to_numpy() * TR
            mk, ls = STYLE[t]
            ax.plot(x, f[key], color=COLORS[t], lw=0.9, ls=ls, marker=mk, ms=2.4, zorder=3,
                    label=HCP_SHORT[t])
            dg = f.degraded.to_numpy(bool)
            ax.scatter(x[dg], f[key].to_numpy()[dg], marker='x', s=22, color='black',
                       lw=0.9, zorder=4)
        ax.set_xlabel('lag (s)', labelpad=1)
        ax.set_ylabel(ylab, labelpad=2)
        ax.set_xlim(1.1, 4.7)
        ax.set_xticks([1.44, 2.16, 2.88, 3.60, 4.32], ['1.44', '2.16', '2.88', '3.60', '4.32'])
        despine(ax)
        F.letter(xs[k] - 11, ROW2 - 2, 'def'[k])

    # legend block under d-f
    lax = F.axes(X0, ROW2 + PH + 7.5, 160, 4)
    lax.axis('off')
    h = [plt.Line2D([], [], color=COLORS[t], lw=0.9, ls=STYLE[t][1], marker=STYLE[t][0], ms=2.4)
         for t in TASKS]
    h += [plt.Line2D([], [], ls='', marker='x', color='black', ms=3.5, mew=0.9),
          plt.Line2D([], [], color='0.75', lw=2.2)]
    lax.legend(h, ['REST1', 'WM', 'REL', 'degraded fit',
                   f'selected lag, τ = {TAU_SEL} TR = {TAU_SEL * TR:.2f} s'],
               loc='center left', ncol=5, handlelength=1.6, columnspacing=1.8,
               borderaxespad=0)

    out = Path(out_stem) if out_stem else HERE / 'Figure_SM_3_A4'
    F.save(out)
    print('saved', out)
    for t in TASKS:
        print(t); print(fits[t].round(4).to_string(index=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
