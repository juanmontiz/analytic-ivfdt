"""Perturbability / nonequilibrium visualisation helpers for the IVFDT HCP notebook.

Three figure families, all consuming the per-task arrays already built in
``IVFDT_HCP_perturbability.ipynb`` Part 1:

1. **Network directed-flux graph (Option A).**  The antisymmetric FDT-violation
   ``I_anti = 1/2 (I_inf - I_inf^T)`` aggregated to the 7 YEO networks gives a
   directed nonequilibrium current between systems.  Drawn as a circular chord
   diagram, one panel per task -- the brain analogue of the Climate
   ``plot_worldmap_flows`` arrow map.  Sign convention: ``F[a, b] > 0`` means a
   net probability current flows *from network a into network b*, so the arrow
   is drawn ``a -> b`` (matching the ``I_anti[i, j] > 0  =>  current i -> j``
   convention verified against the underlying stationary probability current;
   see ``FDT_Calculations_HCP/verify_sign_convention.py``).

2. **Perturbability cortical surface map.**  The per-node perturbability scalar
   ``P_gen_j`` painted on the fsaverage cortical surface via the Desikan-Killiany
   ``aparc`` annotation, one brain per task.  Degrades gracefully (a horizontal
   bar fallback) when the surface atlas / mesh is unavailable, mirroring the
   Climate ``HAS_CARTOPY`` guard.

3. **Node reactivity trajectories.**  Per-parcel ``|P_gen_j|`` connected across
   the 8 conditions (a port of the Climate ``plot_node_metrics_connected``),
   revealing which parcels ramp their reactivity task-to-task.

The module keeps *no* project-specific paths hard-coded: callers pass the YEO7
index partition, the DK62 label rows and the annotation directory explicitly.
"""

from __future__ import annotations

import os
import re

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import networkx as nx

# ── Optional surface-plotting stack (graceful degradation) ────────────────────
try:
    import nibabel as nib
    from nilearn import datasets as _nl_datasets
    from nilearn import plotting as _nl_plotting
    HAS_SURF = True
except Exception:                                             # pragma: no cover
    HAS_SURF = False


# =============================================================================
# 1. Network directed-flux graph  (Option A)
# =============================================================================
def aggregate_network_flux(flux: np.ndarray,
                           rsn_indices: list[np.ndarray]) -> np.ndarray:
    """Aggregate a node-level antisymmetric flux matrix to network resolution.

    Parameters
    ----------
    flux : (N, N) array
        Any antisymmetric parcel-level flux matrix. Production directional
        claims pass the z-scored stationary current ``J_tilde``; the
        antisymmetric IV-FDT part ``1/2 (I_inf - I_inf^T)`` may be passed for
        comparison only, since its sign is not a coordinate-covariant flux
        (see verify_sign_convention.py and NOTES_J_vs_Iskew.md).
    rsn_indices : list of index arrays
        One 0-based parcel-index array per network (the YEO7 partition).

    Returns
    -------
    (n_net, n_net) array
        ``F[a, b] = sum_{i in a, j in b} flux[i, j]`` (row a = source, col b = target).  Antisymmetric by
        construction (``F = -F^T``); the diagonal (intra-network) is ~0.
    """
    n_net = len(rsn_indices)
    F = np.zeros((n_net, n_net))
    for a, ia in enumerate(rsn_indices):
        for b, ib in enumerate(rsn_indices):
            F[a, b] = np.nansum(flux[np.ix_(ia, ib)])
    return F


def compute_phi_node(flux: np.ndarray) -> np.ndarray:
    """Node-level net nonequilibrium outflow (row-sum of the antisymmetric flux).

    Structural analogue of ``aggregate_network_flux``'s row-sum, kept at
    parcel resolution instead of collapsed to networks: ``phi_i > 0`` means
    node i is a net *source* (influential, drives the rest of the network);
    ``phi_i < 0`` means it is a net *sink* (susceptible, driven by the rest).
    Signed -- callers should NOT take ``abs()`` before averaging, the sign is
    the classification.

    Parameters
    ----------
    flux : (N, N) array
        Any antisymmetric parcel-level flux matrix. Production passes the
        z-scored stationary current ``J_tilde``; ``1/2 (I_inf - I_inf^T)`` is
        passed only for the documented comparison, since its sign is not a
        coordinate-covariant flux.

    Returns
    -------
    (N,) array
        ``phi_i = sum_j flux[i, j]`` (row-sum: row = source, col = target).
    """
    return np.sum(flux, axis=1)


def _draw_rsn_direction_graph(I_mat, rsn_names, ax, abs_max,
                              min_frac=0.0, node_size=2000,
                              node_color='whitesmoke', node_font_size=None,
                              layout_scale=1.1, cmap_name='Reds',
                              lw_min=1.0, lw_max=6.0, color_min=None,
                              title=None, title_font_size=None, title_pad=10):
    """Directed-graph panel of one antisymmetric RSN flux matrix.

    Port of the project's ``plot_RSN_direction_graph_global_scale`` (see
    ``example_direction_plots.py``): nodes on a circle, one directed edge per
    supra-threshold off-diagonal entry, edge colour+width encoding ``|I|`` on a
    scale shared across panels (``abs_max``).  Sign convention matches the
    Climate application: ``I[i, j] > 0`` draws the arrow ``i -> j``.
    Returns the ``ScalarMappable`` for a shared colorbar.
    """
    if node_font_size is None:
        node_font_size = plt.rcParams['legend.fontsize']

    A = np.array(I_mat, dtype=float).copy()
    np.fill_diagonal(A, 0.0)
    W = np.abs(A)
    if abs_max is None or abs_max <= 0:
        abs_max = np.max(W) if np.any(W) else 1.0
    if color_min is None:
        color_min = -abs_max
    thr = min_frac * abs_max

    G = nx.DiGraph()
    for i, name in enumerate(rsn_names):
        G.add_node(i, label=name)

    edges, edge_weights = [], []
    N = A.shape[0]
    for i in range(N):
        for j in range(i + 1, N):
            val = A[i, j]
            if abs(val) < thr:
                continue
            src, tgt = (i, j) if val > 0 else (j, i)
            edges.append((src, tgt)); edge_weights.append(abs(val))

    pos = {k: layout_scale * v for k, v in nx.circular_layout(G, scale=1.0).items()}
    cmap = mpl.colormaps[cmap_name]
    norm = mcolors.Normalize(vmin=color_min, vmax=abs_max)
    if edge_weights:
        edge_weights = np.array(edge_weights)
        edge_colors = cmap(norm(edge_weights))
        edge_lw = lw_min + (lw_max - lw_min) * (edge_weights / abs_max)
    else:
        edge_colors, edge_lw = [], []

    margin = 0.9 * (np.sqrt(node_size) / 2.0)
    nx.draw_networkx_nodes(G, pos, node_size=node_size, node_color=node_color,
                           edgecolors='black', ax=ax)
    ec = nx.draw_networkx_edges(G, pos, edgelist=edges, edge_color=edge_colors,
                                width=edge_lw, arrows=True, arrowstyle='-|>',
                                arrowsize=18, connectionstyle='arc3,rad=0.05',
                                min_source_margin=margin, min_target_margin=margin,
                                ax=ax)
    if ec is not None and hasattr(ec, 'set_zorder'):
        ec.set_zorder(3)
    nx.draw_networkx_labels(G, pos, labels={i: n for i, n in enumerate(rsn_names)},
                            font_size=node_font_size, ax=ax)
    # Node markers are sized in points, not data units, so a larger
    # node_size eats into a fixed axis margin -> circles clip the frame
    # and collide with the panel title above. Scale the margin with the
    # marker radius (in points) so the ring always sits well inside the
    # limits regardless of node_size or how many panels share the figure.
    lim = 1.4 + 0.10 * np.sqrt(node_size / 2000.0)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_axis_off(); ax.set_aspect('equal', 'box')
    if title is not None:
        ax.set_title(title, fontsize=title_font_size or plt.rcParams['axes.titlesize'],
                     pad=title_pad)
    return mpl.cm.ScalarMappable(norm=norm, cmap=cmap)


def plot_network_flux_chord(flux_by_task: dict[str, np.ndarray],
                            net_names: list[str],
                            tasks: list[str],
                            ncols: int = 3,
                            min_frac: float = 0.0,
                            cmap_name: str = 'Reds',
                            suptitle: str = 'Directed network flux across conditions',
                            node_font_size=None,
                            title_font_size=None,
                            suptitle_font_size=None,
                            cbar_font_size=None,
                            node_size: int = 2000,
                            suptitle_y: float = 0.98,
                            wspace: float = 0.06,
                            hspace: float = 0.12,
                            title_pad: float = 10,
                            panel_width: float = 3.6,
                            panel_height: float = 3.8,
                            shared_cbar: bool = True,
                            cbar_fraction: float = 0.046,
                            cbar_pad: float = 0.04,
                            cbar_label: str = r'asymmetric $I_\infty$ (net flux magnitude)',
                            save_fn=None,
                            save_stem: str = 'IVFDT_HCP_perturbability_network_flux_graph'):
    r"""Directed RSN-flux graph, one panel per task.

    Parameters
    ----------
    flux_by_task      : {task: (n_net, n_net) antisymmetric flux matrix}
    net_names         : network labels (ring node order)
    tasks             : task order (panel order)
    ncols             : panels per row
    min_frac          : edges with |F| < min_frac * scale_max are hidden
                         (scale_max is the global max if shared_cbar, else
                         each panel's own max)
    cmap_name         : magnitude colormap
    node_font_size    : font size for node labels inside each panel
    title_font_size   : font size for per-panel axis title (task name)
    suptitle_font_size: font size for the figure-level suptitle
    cbar_font_size    : font size for colorbar tick labels and colorbar label
    node_size         : node circle area (matplotlib scatter units)
    suptitle_y        : vertical position of the figure suptitle (0–1)
    wspace            : horizontal space between panel columns (fraction of panel width)
    hspace            : vertical space between panel rows (fraction of panel height)
    title_pad         : gap (points) between each panel's title and its top node
    panel_width       : inches per panel column (figure width = panel_width * ncols)
    panel_height      : inches per panel row (figure height = panel_height * nrows)
    shared_cbar       : if True (default), all panels share one global scale
                         and one colorbar to the right of the figure. If
                         False, each panel is normalised to its own |F| max
                         and gets its own colorbar attached to its axes.
    cbar_fraction     : (shared_cbar=False only) fraction of each panel's
                         width taken by its own colorbar
    cbar_pad          : (shared_cbar=False only) gap between each panel and
                         its own colorbar
    cbar_label        : (shared_cbar=True only) label for the shared colorbar --
                         defaults to the original $I_\infty$-flux wording, but
                         callers plotting a different quantity (e.g. $\tilde J_{ss}$)
                         must override this, since the label is not otherwise
                         derived from `flux_by_task`
    save_fn           : optional callable(stem) -> None to persist the figure
    """
    n = len(tasks)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_width * ncols, panel_height * nrows))
    axes_flat = np.atleast_1d(axes).ravel()
    _cbar_fs = cbar_font_size or plt.rcParams['axes.labelsize']

    if shared_cbar:
        # Global |F| max (off-diagonal) across every task -> one shared scale.
        stack = np.stack([flux_by_task[t] for t in tasks], axis=0).astype(float)
        for k in range(stack.shape[0]):
            np.fill_diagonal(stack[k], np.nan)
        gmax = float(np.nanmax(np.abs(stack))) if np.isfinite(stack).any() else 1.0
        gmax = gmax or 1.0

        sm = None
        for k, task in enumerate(tasks):
            sm = _draw_rsn_direction_graph(
                flux_by_task[task], net_names, axes_flat[k], abs_max=gmax,
                min_frac=min_frac, cmap_name=cmap_name, title=task,
                node_size=node_size, node_font_size=node_font_size,
                title_font_size=title_font_size, title_pad=title_pad)
        for k in range(n, len(axes_flat)):
            axes_flat[k].set_visible(False)

        fig.subplots_adjust(left=0.01, right=0.86, bottom=0.04, top=0.90,
                             wspace=wspace, hspace=hspace)
        cbar_ax = fig.add_axes([0.89, 0.25, 0.015, 0.5])
        cbar = fig.colorbar(sm, cax=cbar_ax)
        cbar.ax.set_ylim(0, gmax)
        cbar.set_label(cbar_label, fontsize=_cbar_fs)
        cbar.ax.tick_params(labelsize=_cbar_fs)
    else:
        # Each panel normalised to its own max, with its own colorbar.
        for k, task in enumerate(tasks):
            ax = axes_flat[k]
            sm = _draw_rsn_direction_graph(
                flux_by_task[task], net_names, ax, abs_max=None,
                min_frac=min_frac, cmap_name=cmap_name, title=task,
                node_size=node_size, node_font_size=node_font_size,
                title_font_size=title_font_size, title_pad=title_pad)
            cbar = fig.colorbar(sm, ax=ax, fraction=cbar_fraction, pad=cbar_pad)
            cbar.ax.tick_params(labelsize=_cbar_fs)
        for k in range(n, len(axes_flat)):
            axes_flat[k].set_visible(False)

        fig.subplots_adjust(wspace=wspace, hspace=hspace)

    _suptitle_fs = suptitle_font_size or plt.rcParams['axes.titlesize']
    fig.suptitle(suptitle, y=suptitle_y, fontsize=_suptitle_fs)
    if save_fn is not None:
        save_fn(save_stem)
    plt.show()


# =============================================================================
# 2. Perturbability cortical surface map
# =============================================================================
def _norm_region(name: str) -> str:
    """Normalise a DK region name for annotation matching (drop non-letters)."""
    return re.sub(r'[^a-z]', '', name.lower())


def build_dk62_surface_maps(values62: np.ndarray,
                            dk62_labels: list[str],
                            annot_dir: str,
                            n_vertices: dict | None = None):
    """Scatter a length-62 parcel vector onto fsaverage vertices per hemisphere.

    The ``lh/rh.aparc.annot`` files are full-resolution fsaverage (163842
    vertices).  FreeSurfer's icosahedral meshes are *nested*, so the first
    ``N`` vertices of fsaverage are exactly the fsaverage-``N`` mesh; passing
    ``n_vertices={'lh': 10242, 'rh': 10242}`` truncates the annotation to the
    low-resolution (fsaverage5) labelling for fast rendering.

    Parameters
    ----------
    values62    : (62,) per-parcel scalar in DK62 CSV row order
    dk62_labels : (62,) DK region labels, e.g. ``'left caudal anterior cingulate'``
    annot_dir   : directory holding ``lh.aparc.annot`` / ``rh.aparc.annot``
    n_vertices  : optional {'lh': int, 'rh': int} to truncate each annotation

    Returns
    -------
    dict | None
        ``{'lh': (V_lh,), 'rh': (V_rh,)}`` vertex arrays (NaN off-parcel), or
        ``None`` if the annotation files are missing / unreadable.
    """
    if not HAS_SURF:
        return None
    paths = {h: os.path.join(annot_dir, f'{h}.aparc.annot') for h in ('lh', 'rh')}
    if not all(os.path.exists(p) for p in paths.values()):
        return None
    try:
        annot = {}
        for h, p in paths.items():
            lab, _ctab, names = nib.freesurfer.read_annot(p)
            if n_vertices is not None and h in n_vertices:
                lab = lab[:n_vertices[h]]
            names = [n.decode() if isinstance(n, bytes) else n for n in names]
            annot[h] = (lab, {_norm_region(nm): i for i, nm in enumerate(names)})
    except Exception:
        return None

    out = {h: np.full(annot[h][0].shape[0], np.nan) for h in ('lh', 'rh')}
    for val, label in zip(values62, dk62_labels):
        hemi = 'lh' if label.lower().startswith('left') else 'rh'
        region = _norm_region(label.split(' ', 1)[1])          # drop left/right
        lab_arr, name2id = annot[hemi]
        rid = name2id.get(region)
        if rid is None:
            continue
        out[hemi][lab_arr == rid] = val
    return out


def plot_perturbability_surface(P_by_task: dict[str, np.ndarray],
                                dk62_labels: list[str],
                                tasks: list[str],
                                annot_dir: str,
                                cmap_name: str = 'viridis',
                                save_fn=None):
    """Cortical-surface map of per-node perturbability, one brain per task.

    Left/right lateral views, shared colour scale across tasks.  Falls back to a
    horizontal bar chart of network-mean values when the surface stack or the
    DK annotation is unavailable.
    """
    # fsaverage5 (10242 verts/hemi) is bundled with nilearn and renders fast;
    # the DK annotation is truncated to it via the nested-mesh property.
    fs = None
    nv = None
    if HAS_SURF:
        try:
            from nilearn import surface as _nl_surface
            fs = _nl_datasets.fetch_surf_fsaverage('fsaverage5')
            nv = {'lh': _nl_surface.load_surf_mesh(fs.infl_left).coordinates.shape[0],
                  'rh': _nl_surface.load_surf_mesh(fs.infl_right).coordinates.shape[0]}
        except Exception:
            fs, nv = None, None

    maps = ({t: build_dk62_surface_maps(P_by_task[t], dk62_labels, annot_dir, nv)
             for t in tasks} if nv is not None else {t: None for t in tasks})
    surface_ok = fs is not None and all(maps[t] is not None for t in tasks)

    if not surface_ok:
        print('  [SKIP] plot_perturbability_surface: surface stack / DK '
              'annotation unavailable — drawing parcel-bar fallback.')
        _plot_surface_fallback(P_by_task, dk62_labels, tasks, cmap_name, save_fn)
        return

    # Consistent colour range across every panel.
    allv = np.concatenate([np.concatenate([maps[t]['lh'], maps[t]['rh']])
                           for t in tasks])
    vmax = float(np.nanmax(allv)); vmin = float(np.nanmin(allv))

    for task in tasks:
        fig, axes = plt.subplots(1, 2, figsize=(7, 2.6),
                                 subplot_kw={'projection': '3d'})
        for ax, (hemi, mesh, view) in zip(axes, [
                ('lh', fs.infl_left,  'lateral'),
                ('rh', fs.infl_right, 'lateral')]):
            _nl_plotting.plot_surf_stat_map(
                mesh, maps[task][hemi], hemi='left' if hemi == 'lh' else 'right',
                view=view, colorbar=False, cmap=cmap_name,
                vmin=vmin, vmax=vmax, bg_on_data=False,
                axes=ax, figure=fig)

        sm = plt.cm.ScalarMappable(cmap=cmap_name,
                                   norm=plt.Normalize(vmin=vmin, vmax=vmax))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=0.015, pad=0.02)
        cbar.set_label(r'perturbability $P^{(\mathrm{gen})}_j$',
                       fontsize=plt.rcParams['axes.labelsize'])
        fig.suptitle(f'Cortical perturbability map — {task}', y=1.02,
                     fontsize=plt.rcParams['axes.titlesize'])
        if save_fn is not None:
            save_fn(f'IVFDT_HCP_perturbability_surface_map_{task}')
        plt.show()


def _plot_surface_fallback(P_by_task, dk62_labels, tasks, cmap_name, save_fn):
    """Horizontal-bar fallback when no cortical surface is available."""
    P = np.array([P_by_task[t] for t in tasks])                # (n_task, 62)
    order = np.argsort(-np.nanmean(P, axis=0))
    fig, ax = plt.subplots(figsize=(9, 12))
    im = ax.imshow(P[:, order].T, aspect='auto', cmap=cmap_name)
    ax.set_xticks(range(len(tasks))); ax.set_xticklabels(tasks, rotation=45, ha='right')
    ax.set_yticks(range(len(dk62_labels)))
    ax.set_yticklabels([dk62_labels[i] for i in order],
                       fontsize=max(4, plt.rcParams['font.size'] - 3))
    ax.set_title('Per-parcel perturbability (surface unavailable — heatmap fallback)')
    fig.colorbar(im, ax=ax, fraction=0.03, label=r'$P^{(\mathrm{gen})}_j$')
    if save_fn is not None:
        save_fn('IVFDT_HCP_perturbability_surface_map_fallback')
    plt.show()


# =============================================================================
# 3. Node reactivity trajectories  (port of Climate plot_node_metrics_connected)
# =============================================================================
def plot_node_reactivity_connected(node_vals_by_task: dict[str, np.ndarray],
                                    node_names: list[str],
                                    tasks: list[str],
                                    top_k: int = 6,
                                    ylabel: str = r'$|P^{(\mathrm{gen})}_j|$',
                                    save_fn=None):
    """Per-parcel reactivity connected across conditions; top movers highlighted.

    Parameters
    ----------
    node_vals_by_task : {task: (62,) per-parcel scalar}
    node_names        : (62,) parcel labels
    tasks             : task order (x-axis)
    top_k             : number of largest-range parcels to colour and label
    ylabel            : y-axis label (LaTeX ok)
    save_fn           : optional callable(stem) -> None
    """
    M = np.array([node_vals_by_task[t] for t in tasks])        # (n_task, 62)
    x = np.arange(len(tasks))
    rng = np.nanmax(M, axis=0) - np.nanmin(M, axis=0)          # per-parcel swing
    movers = np.argsort(-rng)[:top_k]
    colors = plt.cm.tab10(np.linspace(0, 1, max(top_k, 1)))

    fig, ax = plt.subplots(figsize=(11, 6.5))
    # Background: every parcel, faint grey.
    for j in range(M.shape[1]):
        ax.plot(x, M[:, j], '-', color='0.75', lw=0.5, alpha=0.5, zorder=1)
    # Foreground: top movers, coloured + labelled.
    for c, j in enumerate(movers):
        ax.plot(x, M[:, j], 'o-', color=colors[c], lw=1.8, markersize=5,
                markeredgecolor='black', markeredgewidth=0.4, zorder=3,
                label=f'{node_names[j]}  (Δ={rng[j]:.3g})')
    ax.set_xticks(x); ax.set_xticklabels(tasks, rotation=35, ha='right')
    ax.set_ylabel(ylabel, fontsize=plt.rcParams['axes.titlesize'])
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_title(f'Per-parcel reactivity trajectories across conditions '
                 f'(top {top_k} movers highlighted)',
                 fontsize=plt.rcParams['axes.titlesize'])
    ax.legend(fontsize=plt.rcParams['legend.fontsize'], ncol=2, loc='best',
              framealpha=0.9)
    plt.tight_layout()
    if save_fn is not None:
        save_fn('IVFDT_HCP_perturbability_node_reactivity_connected')
    plt.show()
