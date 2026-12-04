#!/usr/bin/env python3
"""
Cortical surface maps of the node-wise I_tot (variance-normalized IV-FDT),
subject-averaged, for W, N3 (AAL90) and REST1, SOCIAL (DK62).

Rendering: nilearn on fsaverage5 (inflated, sulcal-depth background).
  AAL90 : volumetric AAL atlas projected to the surface (most-frequent label
          along each vertex's pial-white segment); cortical vertices that land
          outside every region take the nearest labelled vertex (on the sphere).
          Subcortical regions are not visible on the cortical surface.
  DK62  : FreeSurfer aparc annotation (atlases/{lh,rh}.aparc.annot), matched by
          region name. bankssts, frontal pole and temporal pole are not in DK62
          and stay grey.
  The medial wall (aparc 'unknown' + corpus callosum) is grey in every map.

Node order: both datasets store regions in mirrored order (L1..L45, R45..R1 for
AAL90; L1..L31, R31..R1 for DK62), see
FDT_Neuro_LinHopf_WakeSleep/FIX_AAL90_parcels_order_BUG.md. The label CSVs are
in the same order, and this is checked below.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import nibabel as nib
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from nilearn import datasets, surface, plotting

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_DIR = HERE / 'output_brain'
OUT_DIR.mkdir(exist_ok=True)

AAL90_NII = HERE / 'atlases' / 'AAL90_atlas.nii'
AAL90_CSV = HERE / 'atlases' / 'AAL90_labels_YEO7.csv'
DK62_CSV = HERE / 'atlases' / 'dk62_labels_YEO7.csv'
ANNOT_DIR = HERE / 'atlases'

TASKS = ['W', 'N3', 'REST1', 'SOCIAL']
HCP_TASKS = {'REST1', 'SOCIAL'}
# Node component: total (default), --self or --cross on the command line
#   (METRIC key, label, file-name tag, fixed colour/axis range)
COMPONENTS = {
    'tot': ('I_inf_var_node_tot_sub', r'$I_{\mathrm{tot}}(i)$', 'Itot', (0.25, 0.60)),
    'self': ('I_inf_var_node_self_sub', r'$I_{\mathrm{self}}(i)$', 'Iself', (0.30, 0.62)),
    'cross': ('I_inf_var_node_cross_sub', r'$I_{\mathrm{cross}}(i)$', 'Icross', (0.25, 0.60)),
}
COMPONENT = next((c for c in COMPONENTS if f'--{c}' in sys.argv), 'tot')
ARGS = [a for a in sys.argv[1:] if not a.startswith('--')]
METRIC, METRIC_LABEL, TAG, CLIM = COMPONENTS[COMPONENT]
# One figure per palette: sequential perceptually-uniform, sequential classic,
# and diverging (centre of CLIM as midpoint)
CMAPS = ['viridis', 'plasma', 'inferno', 'magma', 'cividis',
         'YlOrRd', 'Reds', 'RdYlBu_r', 'coolwarm', 'Spectral_r']


def task_file(task):
    """Subject-level IV-FDT .mat file for a task."""
    if task in HCP_TASKS:
        fname = f'Ivar_metrics_Subjects_{task}_Ceffnorm_[1]_Tau_[3]_Freqs_[subject]_nstarts_[10]_loss_[mse_norm]_dk62.mat'
    else:
        fname = f'Ivar_metrics_Subjects_{task}_Ceffnorm_[1]_Tau_[1]_Freqs_[subject]_nstarts_[10]_loss_[mse_norm]_dk62.mat'
    return HERE / fname


# ── Surface ───────────────────────────────────────────────────────────────────
fs = datasets.fetch_surf_fsaverage('fsaverage5')
N_VERT = {h: surface.load_surf_mesh(fs[f'pial_{s}']).coordinates.shape[0]
          for h, s in (('lh', 'left'), ('rh', 'right'))}


def read_aparc(h):
    """DK aparc labels truncated to fsaverage5 (nested icosahedra: the first
    N vertices of fsaverage are the fsaverage5 mesh), plus region names."""
    lab, _, names = nib.freesurfer.read_annot(ANNOT_DIR / f'{h}.aparc.annot')
    return lab[:N_VERT[h]], [n.decode() for n in names]


def medial_wall(h):
    """True on medial-wall vertices (aparc 'unknown' / corpus callosum)."""
    lab, names = read_aparc(h)
    wall = [names.index(n) for n in ('unknown', 'corpuscallosum')]
    return (lab < 0) | np.isin(lab, wall)


MEDIAL = {h: medial_wall(h) for h in ('lh', 'rh')}


# ── AAL90: data column -> AAL116 atlas value -> fsaverage5 vertices ──────────
def aal90_column_to_atlas_value():
    """Atlas value (odd = left, even = right) for each of the 90 data columns.

    Mirrored order: column c < 45 is left region c+1, column c >= 45 is right
    region 90-c.
    """
    c = np.arange(90)
    vals = np.where(c < 45, 2 * c + 1, 2 * (90 - c))
    # The label CSV must follow the same order: right name of column c is the
    # left name of column 89-c with _L -> _R.
    names = pd.read_csv(AAL90_CSV)['label'].tolist()
    for k in range(45, 90):
        assert names[k] == names[89 - k][:-2] + '_R', f'AAL90 CSV order: row {k} {names[k]}'
    return vals


def aal90_vertex_labels():
    """AAL atlas value at each fsaverage5 vertex, per hemisphere."""
    img = nib.load(AAL90_NII)
    out = {}
    for h, s in (('lh', 'left'), ('rh', 'right')):
        lab = surface.vol_to_surf(img, fs[f'pial_{s}'], inner_mesh=fs[f'white_{s}'],
                                  interpolation='nearest_most_frequent')
        lab = np.rint(lab).astype(int)
        # Fill cortical vertices that hit no cerebral region (0, or cerebellum
        # > 90) from the nearest labelled vertex on the sphere
        ok = (lab >= 1) & (lab <= 90)
        holes = ~ok & ~MEDIAL[h]
        sph = surface.load_surf_mesh(fs[f'sphere_{s}']).coordinates
        _, idx = cKDTree(sph[ok]).query(sph[holes])
        lab[holes] = lab[ok][idx]
        out[h] = lab
    return out


_AAL_VALUES = aal90_column_to_atlas_value()
_AAL_VERTS = aal90_vertex_labels()


def aal90_maps(values90):
    """Scatter a length-90 node vector onto fsaverage5 vertices."""
    lut = np.full(117, np.nan)          # AAL116 values; only 1..90 used
    lut[_AAL_VALUES] = values90
    return {h: np.where(MEDIAL[h], np.nan, lut[np.clip(v, 0, 116)])
            for h, v in _AAL_VERTS.items()}


# ── DK62: data column -> DK region name -> fsaverage5 vertices ───────────────
def _norm(name):
    return ''.join(ch for ch in name.lower() if ch.isalpha())


def dk62_maps(values62):
    """Scatter a length-62 node vector onto fsaverage5 vertices by region name."""
    labels = pd.read_csv(DK62_CSV)['label'].tolist()
    out = {}
    for h in ('lh', 'rh'):
        lab, names = read_aparc(h)
        name2id = {_norm(n): i for i, n in enumerate(names)}
        m = np.full(N_VERT[h], np.nan)
        side = 'left' if h == 'lh' else 'right'
        for val, lbl in zip(values62, labels):
            hemi, region = lbl.split(' ', 1)
            if hemi == side:
                m[lab == name2id[_norm(region)]] = val
        out[h] = m
    return out


# The DK62 CSV is mirrored too: right half = left half reversed
_dk = pd.read_csv(DK62_CSV)['label'].tolist()
assert [s.split(' ', 1)[1] for s in _dk[31:]][::-1] == [s.split(' ', 1)[1] for s in _dk[:31]], \
    'DK62 CSV is not in mirrored order'


# ── Load, average over subjects, map ─────────────────────────────────────────
maps, node_means, node_sem, n_sub, node_sub = {}, {}, {}, {}, {}
for t in TASKS:
    X = scipy.io.loadmat(task_file(t))[METRIC]            # (n_sub, n_nodes)
    node_sub[t] = X
    node_means[t] = X.mean(axis=0)
    node_sem[t] = X.std(axis=0, ddof=1) / np.sqrt(X.shape[0])
    n_sub[t] = X.shape[0]
    maps[t] = dk62_maps(node_means[t]) # if t in HCP_TASKS else aal90_maps(node_means[t])
    print(f'{t}: n={n_sub[t]}, {X.shape[1]} nodes, node mean {TAG} '
          f'[{node_means[t].min():.3f}, {node_means[t].max():.3f}]')


# ── Plot: one figure per pair, condition A | vertical colorbar | condition B ──
# Each condition is a 2x2 block (rows: lateral / medial, columns: left / right
# hemisphere); every figure uses the fixed colour range CLIM.
PAIRS = [('N3', 'W'), ('REST1', 'SOCIAL')]   # (left, right)
VIEWS = ['lateral', 'medial']
HEMIS = [('lh', 'left'), ('rh', 'right')]


def plot_pair(tA, tB, cmap):
    vmin, vmax = CLIM
    for t in (tA, tB):
        if node_means[t].min() < vmin or node_means[t].max() > vmax:
            print(f'  WARNING: {t} node values outside CLIM {CLIM}, colours saturate')

    fig = plt.figure(figsize=(12, 4.6))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 0.45, 1, 1], wspace=0.02, hspace=0.0)
    for t, cols in ((tA, (0, 1)), (tB, (3, 4))):
        for r, view in enumerate(VIEWS):
            for c, (h, side) in zip(cols, HEMIS):
                ax = fig.add_subplot(gs[r, c], projection='3d')
                plotting.plot_surf_stat_map(
                    fs[f'infl_{side}'], maps[t][h], hemi=side, view=view,
                    bg_map=fs[f'sulc_{side}'], bg_on_data=False, darkness=0.5,
                    cmap=cmap, vmin=vmin, vmax=vmax, symmetric_cbar=False,
                    colorbar=False, axes=ax, figure=fig)
                if r == 0 and c == cols[0]:
                    atlas = 'DK62' # if t in HCP_TASKS else 'AAL90'
                    ax.text2D(1.0, 1.08, f'{t}  ({atlas}, n={n_sub[t]})',
                              transform=ax.transAxes, ha='center', va='bottom', fontsize=13)

    # Vertical colorbar in the left part of the middle column (room for its
    # label), shortened to 70% of the height
    cax = fig.add_subplot(gs[:, 2])
    pos = cax.get_position()
    cax.set_position([pos.x0 + 0.2 * pos.width, pos.y0 + 0.15 * pos.height,
                      0.15 * pos.width, 0.7 * pos.height])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin, vmax))
    cb = fig.colorbar(sm, cax=cax, orientation='vertical')
    cb.set_ticks([vmin, vmax])           # bottom and top labels only
    cb.set_label(f'{METRIC_LABEL} (subject mean)')

    stem = f'brain_{TAG}_{tA}_vs_{tB}_{cmap}'
    for ext in ('png', 'pdf'):
        fig.savefig(OUT_DIR / f'{stem}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {OUT_DIR / stem}.png + .pdf  (scale [{vmin:.3f}, {vmax:.3f}])')


# ── Region-wise bar plots: subject-mean I_tot (+- SEM) per DK62 region ──────
BAR_COLORS = {'W': 'tab:blue', 'N3': 'tab:orange',
              'REST1': plt.cm.Reds(0.55), 'SOCIAL': plt.cm.Reds(0.9)}
BAR_ORDER = ['N3', 'W', 'REST1', 'SOCIAL']
_dk_df = pd.read_csv(DK62_CSV)
# Undo the mirrored order: left regions 0..30, right regions in the same order
L_IDX = np.arange(31)
R_IDX = 61 - L_IDX
REGIONS = [lbl.split(' ', 1)[1] for lbl in _dk_df['label'][:31]]


def _save(fig, stem):
    for ext in ('png', 'pdf'):
        fig.savefig(OUT_DIR / f'{stem}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {OUT_DIR / stem}.png + .pdf')


def _legend(fig, **kw):
    handles = [plt.Rectangle((0, 0), 1, 1, color=BAR_COLORS[t]) for t in BAR_ORDER]
    labels = [f'{t} (n={n_sub[t]})' for t in BAR_ORDER]
    fig.legend(handles, labels, ncol=4, frameon=False, **kw)


def plot_bars_hemi():
    """V1: horizontal grouped bars, one panel per hemisphere, atlas order."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 12), sharey=True, sharex=True)
    y = np.arange(31)
    h = 0.2
    for ax, idx, side in ((axes[0], L_IDX, 'Left'), (axes[1], R_IDX, 'Right')):
        for k, t in enumerate(BAR_ORDER):
            ax.barh(y + (k - 1.5) * h, node_means[t][idx], height=h,
                    xerr=node_sem[t][idx], color=BAR_COLORS[t],
                    error_kw=dict(lw=0.6, capsize=0))
        ax.set_title(f'{side} hemisphere')
        ax.set_xlabel(f'{METRIC_LABEL} (subject mean ± SEM)')
        ax.grid(axis='x', lw=0.4, alpha=0.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, REGIONS)
    axes[0].set_ylim(-0.6, 30.6)
    axes[0].invert_yaxis()
    axes[0].set_xlim(left=0)
    _legend(fig, loc='upper center', bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    _save(fig, f'bars_{TAG}_regions_hemi')


def plot_bars_yeo():
    """V2: vertical grouped bars over all 62 regions, grouped by Yeo7 network
    (left then right within each network), network bands shaded."""
    lr = np.r_[L_IDX, R_IDX]
    net = _dk_df['yeo7_network'].to_numpy()
    order = np.concatenate([lr[net[lr] == n] for n in np.unique(net)])
    x = np.arange(62)
    w = 0.2
    fig, ax = plt.subplots(figsize=(18, 5))
    for k, t in enumerate(BAR_ORDER):
        ax.bar(x + (k - 1.5) * w, node_means[t][order], width=w,
               yerr=node_sem[t][order], color=BAR_COLORS[t],
               error_kw=dict(lw=0.5, capsize=0))
    nets = _dk_df['yeo7_network'].to_numpy()[order]
    net_names = _dk_df['yeo7_network_name'].to_numpy()[order]
    ymax = max(node_means[t].max() + node_sem[t].max() for t in BAR_ORDER)
    for j, n in enumerate(np.unique(nets)):
        sel = np.flatnonzero(nets == n)
        if j % 2 == 0:
            ax.axvspan(sel[0] - 0.5, sel[-1] + 0.5, color='0.92', zorder=0)
        ax.text(sel.mean(), ymax * (1.03 if j % 2 == 0 else 1.09), net_names[sel[0]],
                ha='center', va='bottom', fontsize=10)
    ticks = [('L ' if i < 31 else 'R ') + _dk_df['label'][i].split(' ', 1)[1] for i in order]
    ax.set_xticks(x, ticks, rotation=90, fontsize=8)
    ax.set_xlim(-0.6, 61.6)
    ax.set_ylim(0, ymax * 1.16)
    ax.set_ylabel(f'{METRIC_LABEL} (subject mean ± SEM)')
    ax.spines[['top', 'right']].set_visible(False)
    _legend(fig, loc='upper center', bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    _save(fig, f'bars_{TAG}_regions_yeo7')


def plot_dots_sorted():
    """V3: point-range (mean ± SEM) per region, hemispheres averaged, regions
    sorted by the W value; lighter than bars for 4 conditions."""
    mean = {t: 0.5 * (node_means[t][L_IDX] + node_means[t][R_IDX]) for t in BAR_ORDER}
    sem = {t: 0.5 * np.sqrt(node_sem[t][L_IDX] ** 2 + node_sem[t][R_IDX] ** 2) for t in BAR_ORDER}
    order = np.argsort(mean['W'])[::-1]
    y = np.arange(31)
    fig, ax = plt.subplots(figsize=(6, 9))
    for k, t in enumerate(BAR_ORDER):
        ax.errorbar(mean[t][order], y + (k - 1.5) * 0.15, xerr=sem[t][order],
                    fmt='o', ms=4, lw=0.8, color=BAR_COLORS[t], label=f'{t} (n={n_sub[t]})')
    ax.set_yticks(y, [REGIONS[i] for i in order])
    ax.set_ylim(-0.6, 30.6)
    ax.invert_yaxis()
    ax.set_xlabel(f'{METRIC_LABEL} (subject mean ± SEM, L/R averaged)')
    ax.grid(axis='both', lw=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='lower center', bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    _save(fig, f'dots_{TAG}_regions_sorted')


def plot_dots_yeo():
    """V4: point-range (mean ± SEM) for all 62 nodes, grouped by Yeo7 network
    (L/R kept separate: some regions change network across hemispheres),
    sorted by the W value within each network, network bands shaded."""
    net = _dk_df['yeo7_network'].to_numpy()
    net_name = _dk_df['yeo7_network_name'].to_numpy()
    order = np.concatenate([np.flatnonzero(net == n)[np.argsort(-node_means['W'][net == n])]
                            for n in np.unique(net)])
    y = np.arange(62)
    fig, ax = plt.subplots(figsize=(6.5, 15))
    for k, t in enumerate(BAR_ORDER):
        ax.errorbar(node_means[t][order], y + (k - 1.5) * 0.15, xerr=node_sem[t][order],
                    fmt='o', ms=3.5, lw=0.8, color=BAR_COLORS[t], label=f'{t} (n={n_sub[t]})')
    nets = net[order]
    for j, n in enumerate(np.unique(nets)):
        sel = np.flatnonzero(nets == n)
        if j % 2 == 0:
            ax.axhspan(sel[0] - 0.5, sel[-1] + 0.5, color='0.92', zorder=0)
        name = net_name[order][sel[0]]
        if len(sel) < 4:                 # narrow band: shorten to fit
            name = name.replace('attention', 'attn.')
        ax.text(1.01, sel.mean(), name.replace(' ', '\n'), transform=ax.get_yaxis_transform(),
                ha='left', va='center', rotation=-90, fontsize=10, linespacing=0.9)
    ticks = [('L ' if i < 31 else 'R ') + _dk_df['label'][i].split(' ', 1)[1] for i in order]
    ax.set_yticks(y, ticks, fontsize=8)
    ax.set_ylim(-0.6, 61.6)
    ax.invert_yaxis()
    ax.set_xlabel(f'{METRIC_LABEL} (subject mean ± SEM)')
    ax.grid(axis='x', lw=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='lower center', bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    _save(fig, f'dots_{TAG}_regions_yeo7')


def plot_dots_sorted_h():
    """V3h: horizontal version of V3 (regions on x, sorted by W)."""
    mean = {t: 0.5 * (node_means[t][L_IDX] + node_means[t][R_IDX]) for t in BAR_ORDER}
    sem = {t: 0.5 * np.sqrt(node_sem[t][L_IDX] ** 2 + node_sem[t][R_IDX] ** 2) for t in BAR_ORDER}
    order = np.argsort(mean['W'])[::-1]
    x = np.arange(31)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for k, t in enumerate(BAR_ORDER):
        ax.errorbar(x + (k - 1.5) * 0.15, mean[t][order], yerr=sem[t][order],
                    fmt='o', ms=4, lw=0.8, color=BAR_COLORS[t], label=f'{t} (n={n_sub[t]})')
    ax.set_xticks(x, [REGIONS[i] for i in order], rotation=60, ha='right', rotation_mode='anchor')
    ax.set_xlim(-0.6, 30.6)
    ax.set_ylabel(f'{METRIC_LABEL}\n(subject mean ± SEM, L/R averaged)')
    ax.grid(axis='both', lw=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=9)
    fig.tight_layout()
    _save(fig, f'dots_{TAG}_regions_sorted_h')


def plot_dots_yeo_h():
    """V4h: horizontal version of V4 (62 nodes on x, grouped by Yeo7)."""
    net = _dk_df['yeo7_network'].to_numpy()
    net_name = _dk_df['yeo7_network_name'].to_numpy()
    order = np.concatenate([np.flatnonzero(net == n)[np.argsort(-node_means['W'][net == n])]
                            for n in np.unique(net)])
    x = np.arange(62)
    fig, ax = plt.subplots(figsize=(16, 5))
    for k, t in enumerate(BAR_ORDER):
        ax.errorbar(x + (k - 1.5) * 0.15, node_means[t][order], yerr=node_sem[t][order],
                    fmt='o', ms=3.5, lw=0.8, color=BAR_COLORS[t], label=f'{t} (n={n_sub[t]})')
    nets = net[order]
    for j, n in enumerate(np.unique(nets)):
        sel = np.flatnonzero(nets == n)
        if j % 2 == 0:
            ax.axvspan(sel[0] - 0.5, sel[-1] + 0.5, color='0.92', zorder=0)
        name = net_name[order][sel[0]]
        if len(sel) < 4:                 # narrow band: shorten to fit
            name = name.replace('attention', 'attn.')
        if len(sel) < 6:
            name = name.replace(' ', '\n')
        ax.text(sel.mean(), 1.01, name, transform=ax.get_xaxis_transform(),
                ha='center', va='bottom', fontsize=10, linespacing=0.9)
    ticks = [('L ' if i < 31 else 'R ') + _dk_df['label'][i].split(' ', 1)[1] for i in order]
    ax.set_xticks(x, ticks, rotation=60, ha='right', rotation_mode='anchor', fontsize=8)
    ax.set_xlim(-0.6, 61.6)
    ax.set_ylabel(f'{METRIC_LABEL} (subject mean ± SEM)')
    ax.grid(axis='y', lw=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.12), ncol=4, frameon=False, fontsize=9)
    fig.tight_layout()
    _save(fig, f'dots_{TAG}_regions_yeo7_h')


# Desikan-Killiany regions grouped by lobe (Desikan et al. 2006), anterior to
# posterior, then the medial cingulate and the insula
LOBES = {
    'Frontal': ['superior frontal', 'rostral middle frontal', 'caudal middle frontal',
                'pars opercularis', 'pars triangularis', 'pars orbitalis',
                'lateral orbitofrontal', 'medial orbitofrontal', 'precentral', 'paracentral'],
    'Parietal': ['postcentral', 'superior parietal', 'inferior parietal', 'supramarginal',
                 'precuneus'],
    'Temporal': ['superior temporal', 'middle temporal', 'inferior temporal',
                 'transverse temporal', 'fusiform', 'entorhinal', 'parahippocampal'],
    'Occipital': ['lateral occipital', 'lingual', 'cuneus', 'pericalcarine'],
    'Cingulate': ['rostral anterior cingulate', 'caudal anterior cingulate',
                  'posterior cingulate', 'isthmus cingulate'],
    'Insula': ['insula'],
}
assert sorted(r for v in LOBES.values() for r in v) == sorted(REGIONS), 'LOBES vs DK62 names'


def plot_dots_lobes_h():
    """V5h: horizontal point-range per region (L/R averaged), grouped by lobe,
    sorted by the W value within each lobe, lobe bands shaded."""
    mean = {t: 0.5 * (node_means[t][L_IDX] + node_means[t][R_IDX]) for t in BAR_ORDER}
    sem = {t: 0.5 * np.sqrt(node_sem[t][L_IDX] ** 2 + node_sem[t][R_IDX] ** 2) for t in BAR_ORDER}
    groups = [[REGIONS.index(r) for r in regs] for regs in LOBES.values()]
    order = np.concatenate([np.array(g)[np.argsort(-mean['W'][g])] for g in groups])
    x = np.arange(31)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for k, t in enumerate(BAR_ORDER):
        ax.errorbar(x + (k - 1.5) * 0.15, mean[t][order], yerr=sem[t][order],
                    fmt='o', ms=4, lw=0.8, color=BAR_COLORS[t], label=f'{t} (n={n_sub[t]})')
    start = 0
    for j, (lobe, g) in enumerate(zip(LOBES, groups)):
        stop = start + len(g)
        if j % 2 == 0:
            ax.axvspan(start - 0.5, stop - 0.5, color='0.92', zorder=0)
        ax.text(0.5 * (start + stop - 1), 1.01, lobe if len(g) > 1 else lobe[:3] + '.',
                transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=10)
        start = stop
    ax.set_xticks(x, [REGIONS[i] for i in order], rotation=60, ha='right', rotation_mode='anchor')
    ax.set_xlim(-0.6, 30.6)
    ax.set_ylabel(f'{METRIC_LABEL}\n(subject mean ± SEM, L/R averaged)')
    ax.grid(axis='y', lw=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.07), ncol=4, frameon=False, fontsize=9)
    fig.tight_layout()
    _save(fig, f'dots_{TAG}_regions_lobes_h')


# ── Is one condition a rescaled copy of another? ───────────────────────────
# Node profiles (62 nodes, subject means) compared with two models:
#   proportional  y = a0 x      (pure scaling: ratio y/x constant over nodes)
#   affine        y = a x + b   (scaling + offset)
# Spatial Pearson r measures pattern similarity regardless of scale. CIs:
# bootstrap over subjects of both conditions (nodes are not independent, so no
# node-level p-values are reported).
SCALE_PAIRS = [('REST1', 'W'), ('REST1', 'SOCIAL'), ('W', 'N3')]   # (x, y)
N_BOOT = 2000


def _scale_stats(x, y):
    a, b = np.polyfit(x, y, 1)
    a0 = (x @ y) / (x @ x)
    # R^2 = 1 - SS_res / SS_tot with the mean squared residual (not its variance),
    # so constrained models are penalised for a constant offset; can be < 0
    r2 = lambda res: 1 - np.mean(res ** 2) / y.var()
    return dict(r=np.corrcoef(x, y)[0, 1], R2_id=r2(y - x), a0=a0, R2_0=r2(y - a0 * x),
                a=a, b=b, R2_1=r2(y - a * x - b))


def plot_scaling():
    rng = np.random.default_rng(0)
    lobe_of = {r: lobe for lobe, regs in LOBES.items() for r in regs}
    node_lobe = [lobe_of[lbl.split(' ', 1)[1]] for lbl in _dk_df['label']]
    lobe_col = dict(zip(LOBES, plt.cm.tab10.colors[2:]))
    fig, axes = plt.subplots(1, len(SCALE_PAIRS), figsize=(4.2 * len(SCALE_PAIRS), 5.3))
    lo, hi = CLIM[0] + 0.01, CLIM[1] + 0.01
    for ax, (tx, ty) in zip(axes, SCALE_PAIRS):
        x, y = node_means[tx], node_means[ty]
        st = _scale_stats(x, y)
        boot = [_scale_stats(*(node_sub[t][rng.integers(0, n_sub[t], n_sub[t])].mean(0)
                               for t in (tx, ty))) for _ in range(N_BOOT)]
        ci = {k: np.percentile([bb[k] for bb in boot], [2.5, 97.5]) for k in st}
        ax.errorbar(x, y, xerr=node_sem[tx], yerr=node_sem[ty], fmt='none',
                    ecolor='0.6', lw=0.5, zorder=1)
        ax.scatter(x, y, s=18, c=[lobe_col[l] for l in node_lobe], zorder=2)
        g = np.array([lo, hi])
        ca, cb_ = ci['a'], ci['b']
        ax.plot(g, g, color='0.5', lw=0.8, ls=':', label=f"identity:  y = x\n    $R^2$ = {st['R2_id']:.2f}")
        ax.plot(g, st['a0'] * g, color='k', lw=1, ls='--',
                label=f"proportional:  y = {st['a0']:.2f} x\n"
                      f"    $R^2$ = {st['R2_0']:.2f}")
        ax.plot(g, st['a'] * g + st['b'], color='k', lw=1.2,
                label=f"affine:  y = {st['a']:.2f} x {'+' if st['b'] >= 0 else '−'} {abs(st['b']):.2f}\n"
                      f"    a ∈ [{ca[0]:.2f}, {ca[1]:.2f}], b ∈ [{cb_[0]:.2f}, {cb_[1]:.2f}]\n"
                      f"    $R^2$ = {st['R2_1']:.2f}")
        ax.legend(loc='upper left', bbox_to_anchor=(0.0, -0.16), fontsize=8, frameon=False,
                  handlelength=2.2, borderaxespad=0)
        ax.set_title(f"{ty} vs {tx}:  r = {st['r']:.2f} [{ci['r'][0]:.2f}, {ci['r'][1]:.2f}]",
                     fontsize=10)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect('equal')
        ax.set_xlabel(f'{METRIC_LABEL} {tx}')
        ax.set_ylabel(f'{METRIC_LABEL} {ty}')
        ax.spines[['top', 'right']].set_visible(False)
        print(f'{ty} vs {tx}: ' + ', '.join(f'{k}={v:.3f} [{ci[k][0]:.3f}, {ci[k][1]:.3f}]'
                                           for k, v in st.items()))
    handles = [plt.Line2D([], [], marker='o', ls='', color=c, label=l) for l, c in lobe_col.items()]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=6,
               frameon=False, fontsize=9)
    fig.tight_layout()
    _save(fig, f'scatter_{TAG}_scaling')


# Optional: render only the palettes named on the command line
#   python plot_brain_Itot.py coolwarm RdYlBu_r
#   python plot_brain_Itot.py bars          (region bar plots only)
#   python plot_brain_Itot.py --self bars   (same, for the self component)
#   python plot_brain_Itot.py --cross scaling  (scaling scatter only)
if ARGS == ['scaling']:
    plot_scaling()
    sys.exit()
plot_bars_hemi()
plot_bars_yeo()
plot_dots_sorted()
plot_dots_yeo()
plot_dots_sorted_h()
plot_dots_yeo_h()
plot_dots_lobes_h()
plot_scaling()
if ARGS != ['bars']:
    for cmap in (ARGS or CMAPS):
        for tA, tB in PAIRS:
            plot_pair(tA, tB, cmap)
