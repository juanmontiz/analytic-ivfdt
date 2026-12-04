"""Supplementary Figure 2: goodness of fit of the linearised Hopf/OU model, HCP (left) and
wake/sleep (right).

  a,b  per-subject Pearson r between empirical and model FC (lag 0) and lagged
       covariance at the fitting lag (both in-sample targets of the fit)
  c,d  r of the lagged covariance at the fitting lag vs at a held-out lag the fit
       never saw (HCP: fit 3 TR = 2.16 s, held out 1 TR = 0.72 s; W/N3: fit 1 TR =
       2.08 s, held out 2 TR = 4.16 s); model side analytic from the fitted
       parameters, no refit
  e    empirical vs model entries for the median subject of REST1, W and N3

All r over the full off-diagonal of the 62x62 matrices (N(N-1) = 3782 entries).
Data (already computed):
  {HCP,WS}/02_gof_fixed_lag/output/GoF_<cond>_..._nstarts_[10]_loss_[mse_norm].npz
  {HCP,WS}/03_gof_independent_lag/output/independent_lag_<cond>_Tau_[fit]_nstarts_[10]_...npz
  {HCP,WS}/Hopf_params_subjects*/Hopf_Params_Subjects_<cond>_..._dk62.mat (matrices, panel e)

Usage: python3 make_figSM2.py [out_stem]  -> Figure_SM_2_A4.{pdf,svg,png}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sm_style import (COLORS, HCP_DIR, HCP_SHORT, HCP_TASKS, WS_DIR, WS_STATES,  # noqa: E402
                      BURST_FRAC, MMFigure, box, despine, plt, violin)

HERE = Path(__file__).resolve().parent
FIG_H = 113.0
TAG = 'nstarts_[10]_loss_[mse_norm]'
FIT_TAU = {'hcp': 3, 'ws': 1}
TR = {'hcp': 0.72, 'ws': 2.08}

# ── layout (mm), columns as in Fig. SM1 ──────────────────────────────────────
X0, U, GAP = 17.0, 14.2, 13.0
XW = X0 + 8 * U + GAP
ROW_A, H_A = 8.0, 24.0
ROW_C, H_C = 45.0, 24.0
ROW_E, H_E = 82.0, 23.0
EXAMPLES = [('hcp', 'REST1'), ('ws', 'W'), ('ws', 'N3')]


def offdiag(M):
    return M[~np.eye(M.shape[0], dtype=bool)]


def load():
    d = {}
    for ds, root, conds in [('hcp', HCP_DIR, HCP_TASKS), ('ws', WS_DIR, WS_STATES)]:
        tau = FIT_TAU[ds]
        for c in conds:
            g = np.load(root / '02_gof_fixed_lag' / 'output' /
                        f'GoF_{c}_Ceffnorm[1]_Tau[{tau}]_Freqs[subject]_{TAG}.npz')
            ind = np.load(root / '03_gof_independent_lag' / 'output' /
                          f'independent_lag_{c}_Tau_[{tau}]_{TAG}.npz')
            assert np.array_equal(g['subject_id'], ind['subject_id']), c
            d[c] = dict(fc=g['r_FC_sub'], cov=g['r_COVtau_sub'],
                        ind=ind['r_covtau_indep_sub'], tau_ind=int(ind['tau_indep']),
                        comb=g['combined_r_sub'])
    # W/N3 subjects with many global signal jumps (burst frames > BURST_FRAC of the run,
    # from the stationarity secondary tests; same subject order, checked by FC match)
    conv = pd.read_csv(WS_DIR / '01_stationarity_checks' / 'secondary_tests' / 'Results' /
                       'convergence_per_subject.csv')
    for c in WS_STATES:
        g = conv[conv.task == c].sort_values('subject_idx')
        assert len(g) == len(d[c]['fc'])
        d[c]['bursty'] = (g.n_burst_frames / g['T']).to_numpy() > BURST_FRAC
    # panel e: matrices of the median subject (by combined r)
    sub = {'hcp': HCP_DIR / 'Hopf_params_subjects_dk62',
           'ws': WS_DIR / 'Hopf_params_subjects_WakeSleep'}
    for ds, c in EXAMPLES:
        m = sio.loadmat(sub[ds] / f'Hopf_Params_Subjects_{c}_Ceffnorm_[1]_Tau_[{FIT_TAU[ds]}]'
                                  f'_Freqs_[subject]_{TAG}_dk62.mat')
        comb = d[c]['comb']
        s = int(np.nanargmin(np.abs(comb - np.nanmedian(comb))))
        ex = {k: offdiag(m[k][s].astype(float)) for k in
              ('FCemp_sub', 'FCsim_sub', 'COVtauemp_sub', 'COVtausim_sub')}
        r_fc = np.corrcoef(ex['FCemp_sub'], ex['FCsim_sub'])[0, 1]
        r_cov = np.corrcoef(ex['COVtauemp_sub'], ex['COVtausim_sub'])[0, 1]
        # the saved per-subject r must be the r of these matrices
        assert abs(r_fc - d[c]['fc'][s]) < 1e-3 and abs(r_cov - d[c]['cov'][s]) < 1e-3, \
            (c, s, r_fc, d[c]['fc'][s], r_cov, d[c]['cov'][s])
        d[c]['ex'] = dict(ex, s=s, r_fc=r_fc, r_cov=r_cov)
    return d


def pair_panel(ax, d, conds, keys, ylim):
    for j, t in enumerate(conds):
        col = COLORS[t]
        for key, off, kind in zip(keys, (-0.2, 0.2), ('dark', 'light')):
            v = d[t][key]
            if kind == 'dark':
                face, edge = col, 'black'
            elif key == 'cov':
                face, edge = (*col[:3], 0.35), 'black'
            else:
                face, edge = 'white', col[:3]
            if v.size <= 30:
                box(ax, j + off, v, face, edge=edge, highlight=d[t].get('bursty'))
            else:
                violin(ax, j + off, v, face, edge=edge)
    ax.set_xlim(-0.6, len(conds) - 0.4)
    ax.set_ylim(*ylim)
    ax.set_xticks(range(len(conds)), [HCP_SHORT.get(c, c) for c in conds])
    ax.tick_params(axis='x', length=0)
    ax.grid(axis='y', color='0.9', lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    despine(ax)


def scatter(ax, x, y, col, r, title, lim):
    ax.plot(lim, lim, color='0.6', lw=0.4, zorder=0)
    ax.scatter(x, y, s=0.6, color=col, lw=0, alpha=0.5, rasterized=True)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect('equal')
    ax.set_xticks([0, 0.5, 1.0][:2 + (lim[1] >= 1)])
    ax.set_yticks([0, 0.5, 1.0][:2 + (lim[1] >= 1)])
    ax.text(0.04, 0.97, f'{title}\nr = {r:.2f}', transform=ax.transAxes, ha='left',
            va='top', fontsize=5)
    despine(ax)


def legend(F, y, handles, labels, ncol):
    lax = F.axes(X0, y, 160, 4)
    lax.axis('off')
    lax.legend(handles, labels, loc='center left', ncol=ncol, handlelength=1.6,
               columnspacing=1.6, borderaxespad=0)


def main(out_stem=None):
    d = load()
    F = MMFigure(FIG_H)
    wh, ww = 8 * U, 2 * U
    F.text(X0, 0.5, 'HCP (968 subjects)', fontsize=6.5, fontweight='bold')
    F.text(XW, 0.5, 'Wake/sleep (15 + 15)', fontsize=6.5, fontweight='bold')
    grey = (0.55, 0.55, 0.55, 1)

    # a, b in-sample targets
    ylim = (0.1, 1.0)
    ax = F.axes(X0, ROW_A, wh, H_A)
    pair_panel(ax, d, HCP_TASKS, ('fc', 'cov'), ylim)
    ax.set_ylabel('r (empirical, model)', labelpad=2)
    ax = F.axes(XW, ROW_A, ww, H_A)
    pair_panel(ax, d, WS_STATES, ('fc', 'cov'), ylim)
    ax.set_yticklabels([])
    F.letter(1.0, ROW_A - 1, 'a')
    F.letter(XW - 9, ROW_A - 1, 'b')
    legend(F, ROW_A + H_A + 4.5,
           [plt.Rectangle((0, 0), 1, 1, fc=grey, ec='black', lw=0.4),
            plt.Rectangle((0, 0), 1, 1, fc=(*grey[:3], 0.35), ec='black', lw=0.4),
            plt.Line2D([], [], ls='', marker='o', mfc='none', mec='black', mew=0.5, ms=3.2)],
           ['FC (lag 0)', 'lagged covariance, fitting lag τ',
            f'W/N3 subject with global signal jumps in > {BURST_FRAC:.0%} of frames'], 3)

    # c, d fitting lag vs held-out lag
    ylim = (0.1, 1.0)
    ax = F.axes(X0, ROW_C, wh, H_C)
    pair_panel(ax, d, HCP_TASKS, ('cov', 'ind'), ylim)
    ax.set_ylabel('r, lagged covariance', labelpad=2)
    ax.set_title(f'fit {FIT_TAU["hcp"] * TR["hcp"]:.2f} s, held out '
                 f'{d["REST1"]["tau_ind"] * TR["hcp"]:.2f} s', fontsize=5.5, loc='right',
                 pad=2, color='0.25')
    ax = F.axes(XW, ROW_C, ww, H_C)
    pair_panel(ax, d, WS_STATES, ('cov', 'ind'), ylim)
    ax.set_yticklabels([])
    ax.set_title(f'fit {FIT_TAU["ws"] * TR["ws"]:.2f} s, held out '
                 f'{d["W"]["tau_ind"] * TR["ws"]:.2f} s', fontsize=5.5, loc='right',
                 pad=2, color='0.25')
    F.letter(1.0, ROW_C - 1, 'c')
    F.letter(XW - 9, ROW_C - 1, 'd')
    legend(F, ROW_C + H_C + 4.5,
           [plt.Rectangle((0, 0), 1, 1, fc=(*grey[:3], 0.35), ec='black', lw=0.4),
            plt.Rectangle((0, 0), 1, 1, fc='white', ec=grey, lw=0.6)],
           ['fitting lag (in-sample)', 'held-out lag (never seen by the fit)'], 2)

    # e examples: median subject, FC and lagged covariance
    n = 2 * len(EXAMPLES)
    sw = 22.0
    sgap = (180.0 - X0 - 4 - n * sw) / (n - 1)
    # common limits per matrix type, so the scatters are comparable
    lims = {}
    for emp, sim in [('FCemp_sub', 'FCsim_sub'), ('COVtauemp_sub', 'COVtausim_sub')]:
        v = np.concatenate([np.r_[d[c]['ex'][emp], d[c]['ex'][sim]] for _, c in EXAMPLES])
        lo, hi = v.min(), v.max()
        lims[emp] = (lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo))
    for i, (ds, c) in enumerate(EXAMPLES):
        ex = d[c]['ex']
        for k, (emp, sim, r, lab, a) in enumerate(
                [('FCemp_sub', 'FCsim_sub', ex['r_fc'], 'FC', 1.0),
                 ('COVtauemp_sub', 'COVtausim_sub', ex['r_cov'], 'C(τ)', 0.45)]):
            x = X0 + (2 * i + k) * (sw + sgap)
            ax = F.axes(x, ROW_E, sw, H_E)
            col = COLORS[c]
            scatter(ax, ex[emp], ex[sim], (*col[:3], 1.0) if k == 0 else
                    tuple(np.array(col[:3]) * 0.55 + 0.45), r, f'{c}, {lab}', lims[emp])
            if i == 0 and k == 0:
                ax.set_ylabel('model', labelpad=1)
            ax.set_xlabel('empirical', labelpad=1)
    F.letter(1.0, ROW_E - 1, 'e')

    out = Path(out_stem) if out_stem else HERE / 'Figure_SM_2_A4'
    F.save(out)
    print('saved', out)
    for c in HCP_TASKS + WS_STATES:
        q = lambda v: '%.3f [%.3f, %.3f]' % tuple(np.nanpercentile(v, [50, 25, 75]))
        diff = d[c]['ind'] - d[c]['cov']
        if 'bursty' in d[c]:
            print(c, 'bursty idx', np.flatnonzero(d[c]['bursty']))
        print(f"{c:10s} FC {q(d[c]['fc'])}  COVfit {q(d[c]['cov'])}  held-out {q(d[c]['ind'])}"
              f"  frac held>fit {np.mean(diff > 0):.2f}  min held {np.nanmin(d[c]['ind']):.2f}")
    for ds, c in EXAMPLES:
        print('example', c, 'subject idx', d[c]['ex']['s'])


if __name__ == '__main__':
    main(*sys.argv[1:])
