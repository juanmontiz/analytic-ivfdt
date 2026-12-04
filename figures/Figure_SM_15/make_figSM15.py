"""Supplementary Figure 15: rho_brk against a model-free irreversibility index (INSIDEOUT), HCP.

  a  INSIDEOUT non-reversibility I(T) against the total violation I_tot^RMS
  b  I(T) against rho_brk
  c  per condition: r(I, I_tot^RMS), r(I, rho_brk) and the partial correlation
     r(I, rho_brk | I_tot^RMS)
  d  the same three pooled correlations against the INSIDEOUT lag T

INSIDEOUT (Deco et al. 2022, Commun Biol 5:572): I(T) = ||FS_fwd(T) - FS_rev(T)||_2,
computed from the raw BOLD series; T = 5 TR selected by that paper's autocorrelation
procedure. Data: HCP 11_complementary_nonequilibrium_metrics/insideout_vs_analytical/
output/insideout_vs_analytical_<COND>.npz (rho_brk, tot_rms, I_T{1,2,4,5,6,8}).
Usage: python3 make_figSM15.py [out_stem]  -> Figure_SM_15_A4.{pdf,svg,png}; prints numbers.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sm_style import COLORS, HCP_DIR, HCP_SHORT, HCP_TASKS, MMFigure, despine  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC = HCP_DIR / '11_complementary_nonequilibrium_metrics/insideout_vs_analytical/output'
T_SEL = 5
T_ALL = [1, 2, 4, 5, 6, 8]
FIG_H = 56.0
SER = {'tot': ('$r(\\mathcal{I},\\,I^{\\mathrm{RMS}}_{\\mathrm{tot}})$', '0.45', 'o'),
       'rho': ('$r(\\mathcal{I},\\,\\rho_{\\mathrm{brk}})$', 'black', 's'),
       'par': ('$r(\\mathcal{I},\\,\\rho_{\\mathrm{brk}}\\,|\\,I^{\\mathrm{RMS}}_{\\mathrm{tot}})$',
               'tab:purple', 'D')}


def partial(x, y, z):
    Z = np.c_[np.ones_like(z), z]
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return pearsonr(rx, ry)[0]


def three(io, rho, tot):
    return {'tot': pearsonr(io, tot)[0], 'rho': pearsonr(io, rho)[0],
            'par': partial(io, rho, tot)}


def main(stem):
    data = {c: np.load(SRC / f'insideout_vs_analytical_{c}.npz') for c in HCP_TASKS}
    io = {c: data[c][f'I_T{T_SEL}'] for c in HCP_TASKS}
    rho = {c: data[c]['rho_brk'] for c in HCP_TASKS}
    tot = {c: data[c]['tot_rms'] for c in HCP_TASKS}
    pool = lambda d: np.concatenate([d[c] for c in HCP_TASKS])  # noqa: E731

    F = MMFigure(FIG_H)
    W, H, Y = 33.0, 33.0, 6.0
    xs = [12.0, 57.0, 101.0, 146.0]
    for k, (yv, ylab) in enumerate([(tot, '$I^{\\mathrm{RMS}}_{\\mathrm{tot}}$'),
                                    (rho, '$\\rho_{\\mathrm{brk}}$')]):
        ax = F.axes(xs[k], Y, W, H)
        for c in HCP_TASKS:
            ax.scatter(io[c], yv[c], s=0.5, lw=0, color=COLORS[c], alpha=0.35, rasterized=True)
        for c in HCP_TASKS:                       # condition medians on top
            ax.scatter(np.median(io[c]), np.median(yv[c]), s=16, color=COLORS[c],
                       edgecolor='black', lw=0.5, zorder=3)
        ax.set_xscale('log')
        ax.set_xticks([0.5, 1, 2, 5, 10])
        ax.set_xticklabels(['0.5', '1', '2', '5', '10'])
        ax.minorticks_off()
        r = pearsonr(pool(io), pool(yv))[0]
        ax.text(0.97, 0.97 if k == 0 else 0.03, f'$r={r:+.2f}$', transform=ax.transAxes,
                ha='right', va='top' if k == 0 else 'bottom')
        ax.set_xlabel(f'INSIDEOUT $\\mathcal{{I}}(T={T_SEL})$')
        ax.set_ylabel(ylab, labelpad=1)
        despine(ax)
        F.letter(xs[k] - 11, 2, 'ab'[k])

    # c: per-condition correlations
    ax = F.axes(xs[2], Y, W, H)
    x = np.arange(len(HCP_TASKS))
    for j, key in enumerate(SER):
        lab, col, mk = SER[key]
        vals = [three(io[c], rho[c], tot[c])[key] for c in HCP_TASKS]
        ax.scatter(x + (j - 1) * 0.22, vals, s=7, marker=mk, color=col, lw=0, label=lab)
    ax.axhline(0, color='0.6', lw=0.4, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([HCP_SHORT[c] for c in HCP_TASKS], rotation=45, ha='right',
                       rotation_mode='anchor')
    ax.set_ylabel('Pearson $r$', labelpad=1)
    ax.set_ylim(-0.6, 0.9)
    despine(ax)
    F.letter(xs[2] - 11, 2, 'c')

    # d: pooled correlations against T
    ax = F.axes(xs[3], Y, W, H)
    for key in SER:
        lab, col, mk = SER[key]
        vals = [three(pool({c: data[c][f'I_T{t}'] for c in HCP_TASKS}), pool(rho),
                      pool(tot))[key] for t in T_ALL]
        ax.plot(T_ALL, vals, color=col, marker=mk, ms=2.2, lw=0.7)
    ax.axhline(0, color='0.6', lw=0.4, zorder=0)
    ax.axvline(T_SEL, color='0.6', lw=0.4, ls=':', zorder=0)
    ax.set_xticks(T_ALL)
    ax.set_xlabel('INSIDEOUT lag $T$ (TR)')
    ax.set_ylabel('Pearson $r$ (pooled)', labelpad=1)
    ax.set_ylim(-0.6, 0.9)
    despine(ax)
    F.letter(xs[3] - 11, 2, 'd')

    # legends as blocks under the panels
    hcond = [F.fig.axes[0].scatter([], [], s=6, color=COLORS[c], label=HCP_SHORT[c])
             for c in HCP_TASKS]
    F.fig.legend(handles=hcond, loc='upper left', ncol=8, handletextpad=0.1,
                 columnspacing=0.9, bbox_to_anchor=(xs[0] / F.w, 1 - 49.0 / F.h))
    hser = [F.fig.axes[2].scatter([], [], s=7, marker=SER[k][2], color=SER[k][1],
                                  label=SER[k][0]) for k in SER]
    F.fig.legend(handles=hser, loc='upper left', ncol=3, handletextpad=0.1,
                 columnspacing=1.2, bbox_to_anchor=(xs[2] / F.w, 1 - 49.0 / F.h))
    F.save(stem)

    # numbers for the text
    pio, prho, ptot = pool(io), pool(rho), pool(tot)
    print(f'n pooled = {pio.size}')
    print('pooled  T=5:', {k: round(v, 3) for k, v in three(pio, prho, ptot).items()},
          f"r(rho,tot)={pearsonr(prho, ptot)[0]:.3f}")
    print(f"spearman pooled: r(I,rho)={spearmanr(pio, prho)[0]:.3f} "
          f"r(I,tot)={spearmanr(pio, ptot)[0]:.3f}")
    for c in HCP_TASKS:
        t3 = three(io[c], rho[c], tot[c])
        print(f'{c:10s} median I={np.median(io[c]):.3f} ' +
              ' '.join(f'{k}={v:+.2f}' for k, v in t3.items()) +
              f' r(rho,tot)={pearsonr(rho[c], tot[c])[0]:+.2f}')
    for t in T_ALL:
        t3 = three(pool({c: data[c][f'I_T{t}'] for c in HCP_TASKS}), prho, ptot)
        print(f'T={t}', ' '.join(f'{k}={v:+.3f}' for k, v in t3.items()))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else str(HERE / 'Figure_SM_15_A4'))
