"""Supplementary Figure 6: network-level magnitude of the IV-FDT, HCP (left) and wake/sleep (right).

  a,b  Yeo7 between-block magnitude I^mag_{A,B} (RMS of the variance-normalised
       IV-FDT over rows in A, columns in B), subject mean; shared colour scale
  c,d  per subject: Limbic magnitude minus the mean of the other six networks
       (each network: mean of its off-diagonal row and column block entries)

Data: {HCP,WS} FDT_Metrics_*/Subjects/Ivar_metrics_Subjects_<c>_...mat
(I_inf_var_matrix_sub); block magnitudes recomputed here as in fdt.ivfdt_metrics.
Usage: python3 make_figSM6.py [out_stem]  -> Figure_SM_6_A4.{pdf,svg,png}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import rankdata, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sm_style import (COLORS, HCP_DIR, HCP_SHORT, HCP_TASKS, WS_DIR, WS_STATES,  # noqa: E402
                      MMFigure, box, despine, minmax_colorbar, plt, violin)

HERE = Path(__file__).resolve().parent
TAG = 'nstarts_[10]_loss_[mse_norm]'
NETS = ['Visual', 'Somatomotor', 'Dorsal attention', 'Ventral attention', 'Limbic',
        'Control', 'Default mode']
LIMBIC = NETS.index('Limbic')
FIG_H = 113.0
X0, U, GAP = 17.0, 14.2, 13.0
XW = X0 + 8 * U + GAP
HX0 = 24.0                          # left edge of the HCP heat maps (room for row names)
HS, HG = 22.0, 3.0                  # heat-map size and gap (mm)
ROW_A = 6.0
ROW_C, H_C = 82.0, 24.0


def yeo_blocks():
    lab = pd.read_csv(HCP_DIR / 'dk62_labels_YEO7.csv')
    assert (lab['index'].to_numpy() == np.arange(1, len(lab) + 1)).all()
    return [np.flatnonzero(lab.yeo7_network.to_numpy() == k) for k in range(1, 8)]


def block_mag(I, blocks):
    """(S, N, N) -> (S, K, K) RMS over each ordered block (as fdt.ivfdt_metrics I_mag)."""
    K = len(blocks)
    out = np.empty((I.shape[0], K, K))
    for a, ia in enumerate(blocks):
        for b, ib in enumerate(blocks):
            out[:, a, b] = np.sqrt(np.mean(I[:, ia][:, :, ib] ** 2, axis=(1, 2)))
    return out


def limbic_diff(M):
    K = M.shape[1]
    scal = []
    for n in range(K):
        others = [j for j in range(K) if j != n]
        scal.append(np.concatenate([M[:, n, others], M[:, others, n]], axis=1).mean(axis=1))
    scal = np.stack(scal, axis=1)
    return scal[:, LIMBIC] - np.delete(scal, LIMBIC, axis=1).mean(axis=1)


def load():
    blocks = yeo_blocks()
    d = {'mag': {}, 'ldiff': {}, 'stats': {}}
    for root, sub, tau, conds in [(HCP_DIR, 'FDT_Metrics_HCP', 3, HCP_TASKS),
                                  (WS_DIR, 'FDT_Metrics_WakeSleep', 1, WS_STATES)]:
        for c in conds:
            m = sio.loadmat(root / sub / 'Subjects' /
                            f'Ivar_metrics_Subjects_{c}_Ceffnorm_[1]_Tau_[{tau}]_Freqs_[subject]_{TAG}_dk62.mat')
            M = block_mag(m['I_inf_var_matrix_sub'], blocks)
            d['mag'][c] = M.mean(axis=0)
            diff = limbic_diff(M)
            d['ldiff'][c] = diff
            r = rankdata(np.abs(diff))
            d['stats'][c] = dict(median=np.median(diff), p=wilcoxon(diff).pvalue,
                                 rbc=(r[diff > 0].sum() - r[diff < 0].sum()) / r.sum(),
                                 frac_neg=np.mean(diff < 0), n=len(diff))
    return d


def heat(ax, M, vmin, vmax, ylab, xlab):
    im = ax.imshow(M, cmap='viridis', vmin=vmin, vmax=vmax, interpolation='none')
    ax.set_xticks(range(7), NETS if xlab else [], rotation=45, ha='right',
                  rotation_mode='anchor', fontsize=5)
    ax.set_yticks(range(7), NETS if ylab else [], fontsize=5)
    ax.tick_params(length=0, pad=1.5)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def main(out_stem=None):
    d = load()
    F = MMFigure(FIG_H)
    F.text(X0, 0.5, 'HCP (968 subjects)', fontsize=6.5, fontweight='bold')
    F.text(XW, 0.5, 'Wake/sleep (15 + 15)', fontsize=6.5, fontweight='bold')

    # a, b block magnitude: HCP 2 x 4, W/N3 stacked
    allv = np.concatenate([m.ravel() for m in d['mag'].values()])
    vmin, vmax = np.floor(allv.min() * 20) / 20, np.ceil(allv.max() * 20) / 20
    row_y = [ROW_A + 3, ROW_A + 3 + HS + 5]
    for j, c in enumerate(HCP_TASKS):
        r, k = divmod(j, 4)
        ax = F.axes(HX0 + k * (HS + HG), row_y[r], HS, HS)
        im = heat(ax, d['mag'][c], vmin, vmax, ylab=k == 0, xlab=r == 1)
        ax.set_title(HCP_SHORT[c], fontsize=5.5, pad=1.5)
    xw = XW + 2.0
    for r, c in enumerate(WS_STATES):
        ax = F.axes(xw, row_y[r], HS, HS)
        heat(ax, d['mag'][c], vmin, vmax, ylab=False, xlab=r == 1)
        ax.set_title(c, fontsize=5.5, pad=1.5)
    cax = F.axes(xw + HS + 2.0, row_y[0] + 2, 1.6, HS - 4)
    minmax_colorbar(F.fig, cax, im, vmin, vmax, fmt='{:.2f}')
    F.letter(1.0, ROW_A - 1, 'a')
    F.letter(XW - 9, ROW_A - 1, 'b')

    # c, d Limbic difference
    lo = min(v.min() for v in d['ldiff'].values())
    ylim = (np.floor(lo * 50) / 50, 0.02)
    wh, ww = 8 * U, 2 * U
    for (x0, w, conds, small, let) in [(X0, wh, HCP_TASKS, False, 'c'),
                                       (XW, ww, WS_STATES, True, 'd')]:
        ax = F.axes(x0, ROW_C, w, H_C)
        ax.axhline(0, color='0.5', lw=0.5)
        for j, c in enumerate(conds):
            (box if small else violin)(ax, j, d['ldiff'][c], COLORS[c])
        ax.set_xlim(-0.6, len(conds) - 0.4)
        ax.set_ylim(*ylim)
        ax.set_xticks(range(len(conds)), [HCP_SHORT.get(c, c) for c in conds])
        ax.tick_params(axis='x', length=0)
        despine(ax)
        if small:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel('limbic − other networks', labelpad=2)
        F.letter(1.0 if let == 'c' else XW - 9, ROW_C - 2, let)

    out = Path(out_stem) if out_stem else HERE / 'Figure_SM_6_A4'
    F.save(out)
    print('saved', out)
    st = pd.DataFrame(d['stats']).T
    st.to_csv(HERE / 'limbic_stats.csv')
    print(st.to_string())
    off = ~np.eye(7, dtype=bool)
    ref = d['mag']['REST1'][off]
    print('I_mag pattern r vs REST1:', {c: round(np.corrcoef(ref, d['mag'][c][off])[0, 1], 2)
                                         for c in HCP_TASKS + WS_STATES})


if __name__ == '__main__':
    main(*sys.argv[1:])
