"""Supplementary Figure 8: directed between-network flux for the six HCP tasks not shown in Fig. 3.

For LANGUAGE, RELATIONAL, WM, EMOTION, GAMBLING and MOTOR (order of Fig. 2):
  left   heatmap of the subject-median z-scored stationary current, Yeo7 blocks,
         J_tilde_{A->B} (row A, column B; positive: A drives B); dot: edge not
         significant (sign-flip permutation p >= 0.05)
  right  the same values as a directed graph (arrow i -> j where J_ij > 0; no
         significance mask; edges below 30 % of the panel's own maximum hidden, as in
         Fig. 3 and 07_J_flux; colour and width on the common scale)
All six tasks share one colour scale (Fig. 3 scales each panel separately).

Data: FDT_Neuro_LinHopf_HCP_DK62/07_J_flux/output/Ceff1_Tau3_subject_var/J_flux_results.npz
Usage: python3 make_figSM8.py [out_stem]  -> Figure_SM_8_A4.{pdf,svg,png}
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sm_style import HCP_DIR, HCP_SHORT, MMFigure, minmax_colorbar, plt  # noqa: E402

sys.path.insert(0, str(HCP_DIR / 'src'))
from fdt.perturbability_plots import _draw_rsn_direction_graph  # noqa: E402

HERE = Path(__file__).resolve().parent
NPZ = HCP_DIR / '07_J_flux/output/Ceff1_Tau3_subject_var/J_flux_results.npz'
TASKS = ['LANGUAGE', 'RELATIONAL', 'WM', 'EMOTION', 'GAMBLING', 'MOTOR']
HEAT_NAMES = ['Vis', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic', 'Cont', 'Default']
NODE_NAMES = ['Vis', 'SM', 'DA', 'SVA', 'Lim', 'Cont', 'Def']    # as in Fig. 3
MIN_FRAC = 0.30
ALPHA = 0.05
FIG_H = 150.0
HS = 30.0                      # heat-map size (mm; was 27 with long tick names)
CS = 34.0                      # chord panel size (mm)
COL_X = [12.0, 102.0]          # left edge of the heat map in each column (was 17, 107)
# font sizes (pt), raised 2026-11-04 (were 5 / 4.5 / 6.5 / 5.5); heat-map axes use
# the short network names of the graphs (key in the caption)
TICK_PT = 6.5                  # heat-map ticks
NODE_PT = 6.0                  # graph node names
NODE_SIZE = 300                # graph circles (230 -> 400 -> 300, 2026-11-04)
TITLE_PT = 8.0                 # task names
CBAR_PT = 6.5                  # colour-bar ticks
CBAR_LABEL_PT = 7.0            # colour-bar labels
TICK_NAMES = NODE_NAMES
ROW_Y = [6.0, 49.0, 92.0]


def main(out_stem=None):
    z = np.load(NPZ)
    names = [str(n) for n in z['rsn_names']]
    assert names == HEAT_NAMES, names
    tasks = list(z['tasks'])
    J = {t: z['J_tilde_median'][tasks.index(t)] for t in TASKS}
    P = {t: z['J_tilde_pvalue'][tasks.index(t)] for t in TASKS}
    off = ~np.eye(7, dtype=bool)
    jmax = max(np.abs(J[t][off]).max() for t in TASKS)
    vmax = np.ceil(jmax * 1e3) / 1e3

    F = MMFigure(FIG_H)
    sm = None
    for k, t in enumerate(TASKS):
        r, c = divmod(k, 2)
        x, y = COL_X[c], ROW_Y[r]
        ax = F.axes(x, y + 3, HS, HS)
        im = ax.imshow(J[t], cmap='RdBu_r', vmin=-vmax, vmax=vmax, interpolation='none')
        ns = (P[t] >= ALPHA) & off
        ii, jj = np.nonzero(ns)
        ax.scatter(jj, ii, s=2.5, color='black', lw=0)
        ax.set_yticks(range(7), TICK_NAMES, fontsize=TICK_PT)
        ax.set_xticks(range(7), TICK_NAMES, rotation=45, ha='right',
                      rotation_mode='anchor', fontsize=TICK_PT)
        ax.tick_params(length=0, pad=1.5)
        for s in ax.spines.values():
            s.set_visible(False)
        F.text(x + HS + 10, y - 1.5, HCP_SHORT[t] if t != 'WM' else 'WM', fontsize=TITLE_PT,
               fontweight='bold', ha='center')
        F.letter(x - 11, y - 1.5, 'abcdef'[k])

        axc = F.axes(x + HS + 8, y, CS, CS)
        # as Fig. 3 / 07_J_flux: no significance mask; hide edges below 30 % of this
        # panel's own max |J| (colour and width stay on the common scale vmax)
        pmax = np.abs(J[t][off]).max()
        sm = _draw_rsn_direction_graph(J[t], NODE_NAMES, axc, abs_max=vmax,
                                       min_frac=MIN_FRAC * pmax / vmax,
                                       cmap_name='Reds', node_size=NODE_SIZE, node_font_size=NODE_PT,
                                       lw_min=0.6, lw_max=2.6)
        for patch in axc.patches:                 # helper uses arrowsize 18 (large panels)
            if hasattr(patch, 'set_mutation_scale'):
                patch.set_mutation_scale(7)
    # shared colour bars at the bottom
    cb_y = ROW_Y[2] + CS + 10          # was +15; room for the bigger labels
    cax = F.axes(40, cb_y, 40, 1.8)
    cb = F.fig.colorbar(im, cax=cax, orientation='horizontal')
    cb.set_ticks([-vmax, 0, vmax])
    cb.set_ticklabels([f'{-vmax:.3f}', '0', f'{vmax:.3f}'])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(width=0.4, length=1.5, labelsize=CBAR_PT)
    cb.set_label('heat maps: signed $\\tilde{J}_{A\\to B}$', labelpad=1, fontsize=CBAR_LABEL_PT)
    cax2 = F.axes(110, cb_y, 40, 1.8)
    cb2 = F.fig.colorbar(sm, cax=cax2, orientation='horizontal')
    cb2.ax.set_xlim(0, vmax)
    cb2.set_ticks([0, vmax])
    cb2.set_ticklabels(['0', f'{vmax:.3f}'])
    cb2.outline.set_linewidth(0.4)
    cb2.ax.tick_params(width=0.4, length=1.5, labelsize=CBAR_PT)
    cb2.set_label('graphs: $|\\tilde{J}_{A\\to B}|$', labelpad=1, fontsize=CBAR_LABEL_PT)

    out = Path(out_stem) if out_stem else HERE / 'Figure_SM_8_A4'
    F.save(out)
    print('saved', out, 'common max', vmax)
    for t in TASKS:
        o = J[t].sum(1)
        print(f'{t:10s} max|J| {np.abs(J[t][off]).max():.4f}  n.s. {int(ns.sum()) if False else int(((P[t] >= ALPHA) & off).sum() // 2)}/21  '
              f'largest |row sum|: {HEAT_NAMES[np.argmax(np.abs(o))]} {o[np.argmax(np.abs(o))]:+.4f}')


if __name__ == '__main__':
    main(*sys.argv[1:])
