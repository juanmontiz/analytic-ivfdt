import numpy as np
import matplotlib as mpl
import matplotlib.colors as mcolors
import networkx as nx

def plot_RSN_direction_graph_global_scale(
    I_mat,
    rsn_names,
    min_frac=0.0,
    node_size=4000,
    node_color="lightgray",
    node_font_size=8,
    layout_scale=0.8,   # 0–1: how much of the axes radius is used
    cmap_name="Reds",
    title=None,
    ax=None,
    abs_max=None,       # global I max
    lw_min=0.5,
    lw_max=5.0,
    color_min=0.0,
):
    if ax is None:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()

    A = np.array(I_mat, dtype=float).copy()
    np.fill_diagonal(A, 0.0)

    W = np.abs(A)

    if abs_max is None:
        abs_max = np.max(W) if np.any(W) else 1.0
    if abs_max <= 0:
        abs_max = 1.0

    thr = min_frac * abs_max

    G = nx.DiGraph()
    for i, name in enumerate(rsn_names):
        G.add_node(i, label=name)

    edges = []
    edge_weights = []

    N = A.shape[0]
    for i in range(N):
        for j in range(i + 1, N):
            val = A[i, j]
            mag = abs(val)
            if mag < thr:
                continue

            if val > 0:
                src, tgt = i, j
            else:
                src, tgt = j, i

            edges.append((src, tgt))
            edge_weights.append(mag)

    # ---------- layout with visible layout_scale ----------
    # unit circle, then shrink/expand positions by layout_scale
    pos_unit = nx.circular_layout(G, scale=1.0)
    radius = layout_scale
    pos = {k: radius * v for k, v in pos_unit.items()}

    # ---------- color & linewidth from I ----------
    cmap = mpl.colormaps[cmap_name]
    norm = mcolors.Normalize(vmin=color_min, vmax=abs_max)

    if edge_weights:
        edge_weights = np.array(edge_weights)
        edge_colors = cmap(norm(edge_weights))
        edge_lw = lw_min + (lw_max - lw_min) * (edge_weights / abs_max)
    else:
        edge_colors = []
        edge_lw = []

    node_radius_pts = np.sqrt(node_size) / 2.0
    margin = 0.9 * node_radius_pts

    nx.draw_networkx_nodes(
        G, pos,
        node_size=node_size,
        node_color=node_color,
        edgecolors="black",
        ax=ax,
    )

    ec = nx.draw_networkx_edges(
        G, pos,
        edgelist=edges,
        edge_color=edge_colors,
        width=edge_lw,
        arrows=True,
        arrowstyle='-|>',
        arrowsize=20,
        connectionstyle="arc3,rad=0.05",
        min_source_margin=margin,
        min_target_margin=margin,
        ax=ax,
    )
    if ec is not None and hasattr(ec, "set_zorder"):
        ec.set_zorder(3)

    nx.draw_networkx_labels(
        G, pos,
        labels={i: name for i, name in enumerate(rsn_names)},
        font_size=node_font_size,
        ax=ax,
    )

    # ---------- fixed axes limits so radius matters ----------
    lim = 1.4   # constant
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)

    ax.set_axis_off()
    ax.set_aspect("equal", "box")
    if title is not None:
        ax.set_title(title)

    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])

    return sm


import matplotlib.colors as mcolors

I_list = [I_RSN_W, I_RSN_N1, I_RSN_N2, I_RSN_N3]

titles = [
    r"Condition W: RSN-level $I_{\infty}^{(\mathrm{var})}$ (asym)",
    r"Condition N1: RSN-level $I_{\infty}^{(\mathrm{var})}$ (asym)",
    r"Condition N2: RSN-level $I_{\infty}^{(\mathrm{var})}$ (asym)",
    r"Condition N3: RSN-level $I_{\infty}^{(\mathrm{var})}$ (asym)",
]

# global max |I| (off-diagonal) across all conditions
stack = np.stack(I_list, axis=0)
stack_abs = np.abs(stack).copy()
for k in range(stack_abs.shape[0]):
    np.fill_diagonal(stack_abs[k], np.nan)
global_abs_max = np.nanmax(stack_abs)

fig, axes = plt.subplots(2, 2, figsize=(10, 10))

# --- draw the four graphs ---
# color_map = "Spectral"
sm_for_cbar = None
for I_mat, title, ax in zip(I_list, titles, axes.flat):
    sm = plot_RSN_direction_graph_global_scale(
        I_mat,
        rsn_names,
        min_frac=0.0,
        node_size=3500,
        node_color="whitesmoke",
        node_font_size=8,
        layout_scale=1.1,
        cmap_name=color_map,
        title=title,
        ax=ax,
        abs_max=global_abs_max,
        lw_min=1.0,
        lw_max=6.0,
        color_min=-global_abs_max,
    )
    sm_for_cbar = sm

# --- tighten subplots & leave a bit of room on the right for the colorbar ---
fig.subplots_adjust(
    left=0.01,   # margins around the whole figure
    right=0.83,  # <--- closer to 1.0 = more space for plots, less for CB
    bottom=0.06,
    top=0.95,
    wspace=0.08, # <--- smaller = plots closer horizontally
    hspace=0.10  # <--- smaller = plots closer vertically
)

# --- small colorbar to the right ---
# [left, bottom, width, height] in figure coordinates (0..1)
cbar_ax = fig.add_axes([0.86, 0.25, 0.02, 0.5])  # thinner & shorter CB
cbar = fig.colorbar(sm_for_cbar, cax=cbar_ax)
cbar.ax.set_ylim(0, global_abs_max)
cbar.set_label(r"Asymmetric part of I")
plt.show()
