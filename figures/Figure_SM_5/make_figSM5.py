"""Supplementary Figure 5: regional statistics of the IV-FDT violation.

  a  W vs N3: rank-biserial r of the node total I_tot(i) per DK62 region (unpaired
     Mann-Whitney, n = 15 vs 15; r > 0 means N3 > W) on the inflated fsaverage5 cortex,
     lateral and medial views. Regions NOT surviving BH-FDR (q = 0.05, 62 regions) are
     outlined in black (52/62 survive, so outlining the survivors would cover the map).
  b  W vs N3: r of the Yeo7 block magnitude mean|I^(var)_ij| over A x B, all 49 ordered
     blocks (rows A, columns B); * p_FDR < 0.05 (BH over the 49 blocks).
  c  W vs N3: r of the block flux J~_{A->B} (mean J~_ij over A x B), 21 pairs A < B
     (J~_{B->A} = -J~_{A->B}, so the lower triangle is redundant); * p_FDR < 0.05 (BH over 21).
  d  HCP, each task vs REST1 (paired Wilcoxon, N = 968): matched-pairs rank-biserial r of
     I_tot(i), 62 regions (rows, grouped by Yeo7) x 7 tasks; r > 0 means task > REST1.
     Dots: p_FDR >= 0.05 (BH over the 434 region x task tests); every other cell is
     significant.

Data (computed by the pipelines' stage 10 notebooks, no model refit):
  WakeSleep 10_regional_statistics/output/Ceff1_Tau1_subject_var/regional_statistics_W_vs_N3.npz
  HCP       10_regional_statistics/output/Ceff1_Tau3_subject_var/regional_statistics_REST1_vs_tasks.npz
Surface: nilearn fsaverage5 + FreeSurfer aparc annotations matched by region name, as in
Figure_2/HCP_WakeSleep_Comparison/plot_brain_Itot.py (bankssts, frontal and temporal pole are
not in DK62 and stay grey; medial wall grey).
Usage: python3 make_figSM5.py [out_stem]  -> Figure_SM_5_A4.{pdf,svg,png}; prints numbers.
"""
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sm_style import HCP_DIR, HCP_SHORT, HCP_TASKS, WS_DIR, MMFigure, minmax_colorbar  # noqa: E402

from nilearn import datasets, plotting, surface  # noqa: E402

HERE = Path(__file__).resolve().parent
WS_NPZ = WS_DIR / '10_regional_statistics/output/Ceff1_Tau1_subject_var/regional_statistics_W_vs_N3.npz'
HCP_NPZ = HCP_DIR / '10_regional_statistics/output/Ceff1_Tau3_subject_var/regional_statistics_REST1_vs_tasks.npz'
ANNOT_DIR = HERE.parent / 'Figure_2/HCP_WakeSleep_Comparison/atlases'
ALPHA = 0.05
CMAP = 'RdBu_r'
FIG_H = 165.0
RSN_SHORT = {'Vis': 'Vis', 'SomMot': 'SomMot', 'DorsAttn': 'DAN', 'SalVentAttn': 'SAL/VAN',
             'Limbic': 'Limbic', 'Cont': 'Cont', 'Default': 'DMN'}
ABBREV = [('anterior', 'ant.'), ('posterior', 'post.'), ('middle', 'mid.'), ('superior', 'sup.'),
          ('inferior', 'inf.'), ('temporal', 'temp.'), ('frontal', 'front.'), ('cingulate', 'cing.'),
          ('parietal', 'par.'), ('orbitofront.', 'orbitofr.'), ('occipital', 'occ.'),
          ('parahippocampal', 'parahippoc.'), ('supramarginal', 'supramarg.')]


def short_region(label):
    hemi, name = label.split(' ', 1)
    for a, b in ABBREV:
        name = name.replace(a, b)
    return f"{'L' if hemi == 'left' else 'R'} {name}"


# ---------------------------------------------------------------- surface mapping
FS = datasets.fetch_surf_fsaverage('fsaverage5')
N_VERT = {h: surface.load_surf_mesh(FS[f'pial_{s}']).coordinates.shape[0]
          for h, s in (('lh', 'left'), ('rh', 'right'))}


def read_aparc(h):
    lab, _, names = nib.freesurfer.read_annot(ANNOT_DIR / f'{h}.aparc.annot')
    return lab[:N_VERT[h]], [n.decode() for n in names]


def _norm(name):
    return ''.join(ch for ch in name.lower() if ch.isalpha())


def dk62_maps(values, labels):
    """Length-62 node vector -> per-hemisphere fsaverage5 vertex maps (NaN off-atlas)."""
    out = {}
    for h in ('lh', 'rh'):
        lab, names = read_aparc(h)
        name2id = {_norm(n): i for i, n in enumerate(names)}
        m = np.full(N_VERT[h], np.nan)
        side = 'left' if h == 'lh' else 'right'
        for val, lbl in zip(values, labels):
            hemi, region = lbl.split(' ', 1)
            if hemi == side:
                m[lab == name2id[_norm(region)]] = val
        out[h] = m
    return out


def brain_panel(F, x0, y0, r, q, labels, vmax):
    maps = dk62_maps(r, labels)
    # one ROI id per non-significant region, for the outlines
    ns_ids = np.where(q >= ALPHA, np.arange(1, len(r) + 1), 0).astype(float)
    rois = dk62_maps(ns_ids, labels)
    W, H = 46.0, 31.0
    for row, view in enumerate(('lateral', 'medial')):
        for col, (h, side) in enumerate((('lh', 'left'), ('rh', 'right'))):
            ax = F.axes(x0 + col * (W + 1), y0 + row * (H + 0.5), W, H, projection='3d')
            plotting.plot_surf_stat_map(
                FS[f'infl_{side}'], maps[h], hemi=side, view=view, bg_map=FS[f'sulc_{side}'],
                bg_on_data=False, darkness=0.5, cmap=CMAP, vmin=-vmax, vmax=vmax,
                symmetric_cbar=True, colorbar=False, axes=ax, figure=F.fig)
            roi = np.nan_to_num(rois[h]).astype(int)
            lv = [int(v) for v in np.unique(roi) if v > 0]
            if lv:
                plotting.plot_surf_contours(FS[f'infl_{side}'], roi, hemi=side, levels=lv,
                                            colors=['black'] * len(lv), axes=ax, figure=F.fig)
            for c in ax.collections:
                c.set_rasterized(True)
            ax.set_box_aspect(None, zoom=1.35)
            if row == 0:
                ax.text2D(0.5, 0.98, 'Left' if h == 'lh' else 'Right', transform=ax.transAxes,
                          ha='center', va='top')
    return 2 * W + 1, 2 * H + 0.5


def block_panel(ax, R, Q, names, upper_only=False):
    K = len(names)
    M = R.copy()
    im = ax.imshow(M, cmap=CMAP, vmin=-1, vmax=1)
    for a in range(K):
        for b in range(K):
            if np.isfinite(Q[a, b]) and Q[a, b] < ALPHA:
                ax.text(b, a + 0.12, '*', ha='center', va='center', fontsize=7, color='black')
    if upper_only:
        for a in range(K):
            for b in range(a + 1):
                ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, color='white', lw=0))
    short = [RSN_SHORT[n] for n in names]
    ax.set_xticks(range(K), short, rotation=45, ha='right', rotation_mode='anchor')
    ax.set_yticks(range(K), short)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def main(stem):
    ws = np.load(WS_NPZ, allow_pickle=False)
    hcp = np.load(HCP_NPZ, allow_pickle=False)
    labels = [str(s) for s in ws['region_labels']]
    names = [str(s) for s in ws['rsn_names']]
    net = np.array([str(s) for s in ws['region_net']])

    F = MMFigure(FIG_H)

    # a: cortical map of W-vs-N3 r (I_tot)
    w, h = brain_panel(F, 4.0, 4.0, ws['r_tot'], ws['q_tot'], labels, vmax=1.0)
    cax = F.axes(4.0 + w + 2.0, 14.0, 2.2, 40.0)
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(-1, 1))
    minmax_colorbar(F.fig, cax, sm, -1, 1, zero=True,
                    label='rank-biserial $r$, $I_{\\mathrm{tot}}(i)$: N3 vs W')
    F.letter(0.5, 2.0, 'a')

    # b, c: Yeo7 block effect sizes, W vs N3
    yb, sz = 82.0, 42.0
    axb = F.axes(18.0, yb, sz, sz)
    block_panel(axb, ws['r_Iblk'], ws['q_Iblk'], names)
    axb.set_title('$\\overline{|I|}_{A,B}$', pad=2)
    axb.set_ylabel('$A$', labelpad=1)
    axb.set_xlabel('$B$', labelpad=1)
    F.letter(0.5, yb - 6.0, 'b')
    axc = F.axes(74.0, yb, sz, sz)
    imc = block_panel(axc, ws['r_Jblk'], ws['q_Jblk'], names, upper_only=True)
    axc.set_title('$\\tilde J_{A\\to B}$', pad=2)
    axc.set_xlabel('$B$ (target)', labelpad=1)
    axc.set_ylabel('$A$ (source)', labelpad=1)
    F.letter(60.0, yb - 6.0, 'c')
    cax = F.axes(118.5, yb + 4.0, 2.2, sz - 8.0)
    minmax_colorbar(F.fig, cax, imc, -1, 1, zero=True, label='$r$: N3 vs W')

    # d: HCP region x task effect sizes (tasks in Fig. 2 order)
    tasks = [str(t) for t in hcp['tasks']]
    tord = [tasks.index(t) for t in HCP_TASKS[1:]]
    order = np.concatenate([np.flatnonzero(net == n) for n in names])
    R = hcp['r_tot'][order][:, tord]
    Q = hcp['q_tot'][order][:, tord]
    vmax = 1.0
    xd, yd, wd, hd = 150.0, 10.0, 24.0, 140.0
    axd = F.axes(xd, yd, wd, hd)
    imd = axd.imshow(R, cmap=CMAP, vmin=-vmax, vmax=vmax, aspect='auto', interpolation='nearest')
    yy, xx = np.nonzero(Q >= ALPHA)
    axd.scatter(xx, yy, s=1.5, color='black', lw=0)
    axd.set_xticks(range(len(tord)), [HCP_SHORT[t] for t in HCP_TASKS[1:]], rotation=45,
                   ha='right', rotation_mode='anchor')
    axd.xaxis.tick_top()
    axd.set_xticklabels([HCP_SHORT[t] for t in HCP_TASKS[1:]], rotation=45, ha='left',
                        rotation_mode='anchor')
    axd.set_yticks(range(len(order)), [short_region(labels[i]) for i in order])
    axd.tick_params(length=0, pad=1)
    pos = 0
    for n in names:
        k = int((net == n).sum())
        if pos:
            axd.axhline(pos - 0.5, color='black', lw=0.5)
        axd.text(len(tord) - 0.3, pos + k / 2 - 0.5, RSN_SHORT[n], rotation=-90, ha='left',
                 va='center')
        pos += k
    for s in axd.spines.values():
        s.set_linewidth(0.4)
    cax = F.axes(xd, yd + hd + 3.0, wd, 2.0)
    cb = F.fig.colorbar(imd, cax=cax, orientation='horizontal')
    cb.set_ticks([-vmax, 0, vmax])
    cb.set_ticklabels(['-1', '0', '1'])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(width=0.4, length=1.5)
    cb.set_label('$r$, $I_{\\mathrm{tot}}(i)$: task vs REST1', labelpad=1)
    F.letter(122.0, 2.0, 'd')

    F.save(stem)

    # numbers for the caption / text
    print(f"a: W vs N3 I_tot: {int((ws['q_tot'] < ALPHA).sum())}/62 p_FDR<0.05; r in "
          f"[{ws['r_tot'].min():+.2f}, {ws['r_tot'].max():+.2f}]")
    print(f"b: |I| blocks: {int((ws['q_Iblk'] < ALPHA).sum())}/49 p_FDR<0.05")
    print(f"c: J~ pairs: {int(np.nansum(ws['q_Jblk'] < ALPHA))}/21 p_FDR<0.05")
    print(f"d: HCP: {int((Q < ALPHA).sum())}/434 p_FDR<0.05; r in [{R.min():+.2f}, {R.max():+.2f}]")


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else str(HERE / 'Figure_SM_5_A4'))
