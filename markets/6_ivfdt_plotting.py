#!/usr/bin/env python3
"""
6_ivfdt_plotting.py — Step 5b: IV-FDT Result Visualisation

Active functions (wired to notebook)
-------------------------------------
plot_financial_ianti_flows_anim — MP4 animation of I_anti flows for sliding windows
plot_financial_jss_flows_anim   — MP4 animation of J_ss probability current
"""

import numpy as np
import matplotlib.pyplot as plt


# =============================================================================
# Helper: Dual-format figure saving
# =============================================================================

def _save_figure_png_svg(save_path, fig=None, dpi=200, save_svg=True):
    """
    Save matplotlib figure in PNG format (and optionally SVG).

    Parameters
    ----------
    save_path : str or None
        Path without extension (e.g., '/out/fig_name'). If None, no save.
    fig : matplotlib.figure.Figure or None
        Figure to save. If None, uses plt.gcf().
    dpi : int
        Dots per inch for PNG (default: 200). SVG is vector, DPI-independent.
        save_svg : bool
        If True, also save as SVG (vector format). Default is False (PNG only).

    Creates
    -------
    {save_path}.png (raster, DPI-dependent) — always created
    {save_path}.svg (vector) — only if save_svg=True
    """
    if save_path is None:
        return
    _fig = fig if fig is not None else plt.gcf()
    _fig.savefig(f'{save_path}.png', dpi=dpi, bbox_inches='tight', format='png')
    if save_svg:
        _fig.savefig(f'{save_path}.svg', dpi=dpi, bbox_inches='tight', format='svg')


# =============================================================================
# 6I. Financial-data flow plots (no geographic coordinates)
#     Replacements for the world-map animations in sections 6.2 and 6.3
#     when working with market / financial time series.
# =============================================================================

def _get_sector_order(node_names, sector_map):
    """Return sort indices that group node_names by sector.
    Delegates to 0_load_financial_data.get_sector_order to avoid duplication."""
    import importlib.util, sys, os
    _HERE = os.path.dirname(__file__)
    spec = importlib.util.spec_from_file_location(
        'load_financial_data', os.path.join(_HERE, '0_load_financial_data.py'))
    mod = importlib.util.module_from_spec(spec)
    sys.modules['load_financial_data'] = mod
    spec.loader.exec_module(mod)
    return mod.get_sector_order(node_names, sector_map)


def _sector_colors(unique_sectors, cmap_name='tab10'):
    """Return a stable color dict for sector labels.
    Delegates to 0_load_financial_data.get_sector_colors to avoid duplication."""
    import importlib.util, sys, os
    _HERE = os.path.dirname(__file__)
    spec = importlib.util.spec_from_file_location(
        'load_financial_data', os.path.join(_HERE, '0_load_financial_data.py'))
    mod = sys.modules.get('load_financial_data')
    if mod is None:
        mod = importlib.util.module_from_spec(spec)
        sys.modules['load_financial_data'] = mod
        spec.loader.exec_module(mod)
    _, palette = mod.get_sector_colors(
        unique_sectors, {s: s for s in unique_sectors}, cmap_name=cmap_name)
    return palette


# =============================================================================
# Animation functions for sliding windows
# =============================================================================

def plot_financial_ianti_flows_anim(results_dict, node_names, window_labels=None,
                                     sector_map=None, save_path=None,
                                     threshold_frac=0.10, dpi=100, fps=4,
                                     font_scale=1.0):
    """Create MP4 animation of antisymmetric flows for sliding windows."""
    if not results_dict:
        print("  [SKIP] plot_financial_ianti_flows_anim: empty results_dict.")
        return
    
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Patch
    
    # Font scaling helper
    def _fs(key, d=10):
        return round((int(plt.rcParams[key]) if isinstance(plt.rcParams[key], (int, float)) else d) * font_scale)
    
    all_windows = list(results_dict.keys())
    if window_labels is None:
        window_labels = all_windows
    
    if sector_map is None:
        sector_map = {}
    
    d = len(node_names)
    idx, s_names, s_sectors, s_bounds = _get_sector_order(node_names, sector_map)
    
    unique_sectors = sorted(set(s_sectors))
    palette = _sector_colors(unique_sectors)
    
    # Compute shared vmax over all frames (99th percentile)
    all_I_anti = np.array([results_dict[w].get('I_anti', np.zeros((d, d))) for w in all_windows])
    vmax = np.nanpercentile(np.abs(all_I_anti), 99)
    if vmax == 0:
        vmax = 1.0
    
    # Create figure
    fig, (ax_h, ax_b) = plt.subplots(1, 2, figsize=(14, 6.5),
                                       gridspec_kw={'width_ratios': [2.2, 1]})
    
    # CRITICAL: Set margins BEFORE creating plot elements
    # top=0.85 leaves 15% space at top for the figure-level title
    # right=0.88 leaves 12% space on right for the legend column
    fig.subplots_adjust(bottom=0.12, top=0.85, left=0.04, right=0.88, wspace=0.25)
    
    # Initialize heatmap
    I_sorted_0 = all_I_anti[0][np.ix_(idx, idx)]
    I_display_0 = I_sorted_0.copy()
    thresh = threshold_frac * vmax
    I_display_0[np.abs(I_sorted_0) < thresh] = 0.0
    
    im_h = ax_h.imshow(I_display_0, cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                       aspect='auto', interpolation='nearest')
    ax_h.set_xticks(range(d))
    ax_h.set_xticklabels(s_names, rotation=45, ha='right',
                         fontsize=max(_fs('xtick.labelsize') - 2, 5))
    ax_h.set_yticks(range(d))
    ax_h.set_yticklabels(s_names, fontsize=max(_fs('xtick.labelsize') - 2, 5))
    ax_h.set_title(r'$I^{\rm anti}$ (sector-grouped)')
    plt.colorbar(im_h, ax=ax_h, fraction=0.03, pad=0.02, label=r'$I^{\rm anti}_{ij}$')
    
    # Draw sector boundaries on heatmap
    for b in s_bounds:
        ax_h.axhline(b - 0.5, color='k', lw=0.8, alpha=0.5)
        ax_h.axvline(b - 0.5, color='k', lw=0.8, alpha=0.5)
    
    # Initialize bar chart
    net_out_0 = np.array([np.sum(I_sorted_0[i, :]) for i in range(d)])
    colors_bar = [palette[s_sectors[i]] for i in range(d)]
    bar_container = ax_b.barh(range(d), net_out_0, color=colors_bar, edgecolor='none', alpha=0.85)
    ax_b.set_yticks(range(d))
    ax_b.set_yticklabels(s_names, fontsize=max(_fs('xtick.labelsize') - 2, 5))
    ax_b.invert_yaxis()
    ax_b.axvline(0, color='k', lw=0.8, linestyle='--')
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    ax_b.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax_b.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:.1e}'))
    ax_b.set_xlabel('Net outflow\n$\\sum_j I^{\\rm anti}_{ij}$', fontsize=_fs('xtick.labelsize') - 1)
    
    # Draw sector boundaries on bar chart
    for b in s_bounds:
        ax_b.axhline(b - 0.5, color='k', lw=0.5, alpha=0.3)
    
    # Title: positioned well above the plot area (top=0.85) at y=0.95 inside figure
    title_text = fig.text(0.5, 0.95, 'Directed IV-FDT Antisymmetric Flows', 
                          ha='center', va='top', 
                          fontsize=_fs('axes.titlesize', 13),
                          fontweight='medium')
    
    # Legend: as a column to the right of the right panel
    legend_elements = [Patch(facecolor=palette[s], label=s.replace(' & ', '\x00').replace(' ', '\n').replace('\x00', ' & '), alpha=0.85) for s in sorted(palette)]
    fig.legend(handles=legend_elements, loc='center left', ncol=1,
               bbox_to_anchor=(0.89, 0.5), 
               fontsize=_fs('xtick.labelsize'),
               framealpha=0, title='Sector', title_fontsize=_fs('xtick.labelsize'), labelspacing=1.5)
    
    def _update(frame):
        I_anti = results_dict[all_windows[frame]].get('I_anti', np.zeros((d, d)))
        I_sorted = I_anti[np.ix_(idx, idx)]
        
        I_display = I_sorted.copy()
        I_display[np.abs(I_sorted) < thresh] = 0.0
        im_h.set_data(I_display)
        
        net_out = np.array([np.sum(I_sorted[i, :]) for i in range(d)])
        for bar, height in zip(bar_container, net_out):
            bar.set_width(height)
        
        title_text.set_text(f'Directed IV-FDT Antisymmetric Flows Between Stocks\n Window: {window_labels[frame]}')

        return [im_h] + list(bar_container) + [title_text]
    
    anim = FuncAnimation(fig, _update, frames=len(all_windows), interval=250/fps, blit=False)
    
    if save_path:
        import tempfile
        import shutil
        import os
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as f:
            tmp_path = f.name
        anim.save(tmp_path, writer='ffmpeg', fps=fps, dpi=dpi,
                  extra_args=['-vcodec', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '26'])
        base_path = save_path.rsplit('.', 1)[0] if '.' in save_path else save_path
        shutil.copy(tmp_path, f'{base_path}.mp4')
        saved_size_mb = os.path.getsize(f'{base_path}.mp4') / (1024**2)
        print(f'✓ Saved: {base_path}.mp4 ({saved_size_mb:.1f} MB)')
        os.unlink(tmp_path)
    plt.close(fig)


def plot_financial_jss_flows_anim(results_dict, node_names, window_labels=None,
                                   sector_map=None, save_path=None,
                                   use_norm=True, threshold_frac=0.10, dpi=100, fps=4,
                                   font_scale=1.0):
    """Create MP4 animation of probability current for sliding windows."""
    if not results_dict:
        print("  [SKIP] plot_financial_jss_flows_anim: empty results_dict.")
        return
    
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Patch
    
    # Font scaling helper
    def _fs(key, d=10):
        return round((int(plt.rcParams[key]) if isinstance(plt.rcParams[key], (int, float)) else d) * font_scale)
    
    all_windows = list(results_dict.keys())
    if window_labels is None:
        window_labels = all_windows
    
    if sector_map is None:
        sector_map = {}
    
    d = len(node_names)
    idx, s_names, s_sectors, s_bounds = _get_sector_order(node_names, sector_map)
    
    unique_sectors = sorted(set(s_sectors))
    palette = _sector_colors(unique_sectors)
    
    # Compute shared vmax over all frames (99th percentile)
    all_J_ss = []
    for w in all_windows:
        res = results_dict.get(w)
        if res is None:
            continue
        Gamma = res.get('Gamma')
        V_inf = res.get('V_inf')
        Q = res.get('Q')
        if Gamma is None or V_inf is None or Q is None:
            continue
        J_ss = Gamma @ V_inf - 0.5 * Q
        if use_norm:
            V_diag = np.diag(V_inf)
            denom = np.sqrt(np.outer(V_diag, V_diag))
            denom[denom == 0] = 1.0
            J_ss = J_ss / denom
        all_J_ss.append(np.abs(J_ss))
    
    if all_J_ss:
        vmax = np.nanpercentile(np.concatenate([x.ravel() for x in all_J_ss]), 99)
    else:
        vmax = 1.0
    if vmax == 0:
        vmax = 1.0
    
    # Create figure
    fig, (ax_h, ax_b) = plt.subplots(1, 2, figsize=(14, 6.5),
                                       gridspec_kw={'width_ratios': [2.2, 1]})
    
    # CRITICAL: Set margins BEFORE creating plot elements
    # top=0.85 leaves 15% space at top for the figure-level title
    # right=0.88 leaves 12% space on right for the legend column
    fig.subplots_adjust(bottom=0.12, top=0.85, left=0.04, right=0.88, wspace=0.25)
    
    # Get first window for initialization
    res_0 = results_dict.get(all_windows[0])
    if res_0 is None:
        print("  [ERROR] First window is None")
        return
    
    Gamma_0 = res_0.get('Gamma', np.zeros((d, d)))
    V_inf_0 = res_0.get('V_inf', np.eye(d))
    Q_0 = res_0.get('Q', np.zeros((d, d)))
    J_ss_0 = Gamma_0 @ V_inf_0 - 0.5 * Q_0
    if use_norm:
        V_diag_0 = np.diag(V_inf_0)
        denom_0 = np.sqrt(np.outer(V_diag_0, V_diag_0))
        denom_0[denom_0 == 0] = 1.0
        J_ss_0 = J_ss_0 / denom_0
    
    J_sorted_0 = J_ss_0[np.ix_(idx, idx)]
    J_display_0 = J_sorted_0.copy()
    thresh = threshold_frac * vmax
    J_display_0[np.abs(J_sorted_0) < thresh] = 0.0
    
    im_h = ax_h.imshow(J_display_0, cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                       aspect='auto', interpolation='nearest')
    ax_h.set_xticks(range(d))
    ax_h.set_xticklabels(s_names, rotation=45, ha='right',
                         fontsize=max(_fs('xtick.labelsize') - 2, 5))
    ax_h.set_yticks(range(d))
    ax_h.set_yticklabels(s_names, fontsize=max(_fs('xtick.labelsize') - 2, 5))
    norm_tag = ' (normalised)' if use_norm else ''
    ax_h.set_title(f'$J_{{ss}}^{{\\rm anti}}${norm_tag}')
    cbar_label = r'$J^{\rm anti}_{ss,ij}$' + (' (norm.)' if use_norm else '')
    plt.colorbar(im_h, ax=ax_h, fraction=0.03, pad=0.02, label=cbar_label)
    
    # Draw sector boundaries on heatmap
    for b in s_bounds:
        ax_h.axhline(b - 0.5, color='k', lw=0.8, alpha=0.5)
        ax_h.axvline(b - 0.5, color='k', lw=0.8, alpha=0.5)
    
    # Initialize bar chart
    net_current_0 = np.array([np.sum(J_sorted_0[i, :]) for i in range(d)])
    colors_bar = [palette[s_sectors[i]] for i in range(d)]
    bar_container = ax_b.barh(range(d), net_current_0, color=colors_bar, edgecolor='none', alpha=0.85)
    ax_b.set_yticks(range(d))
    ax_b.set_yticklabels(s_names, fontsize=max(_fs('xtick.labelsize') - 2, 5))
    ax_b.invert_yaxis()
    ax_b.axvline(0, color='k', lw=0.8, linestyle='--')
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    ax_b.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax_b.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:.1e}'))
    ax_b.set_xlabel('Net current\n$\\sum_j J_{ss}^{\\rm anti}[i,j]$', fontsize=_fs('xtick.labelsize') - 1)
    
    # Draw sector boundaries on bar chart
    for b in s_bounds:
        ax_b.axhline(b - 0.5, color='k', lw=0.5, alpha=0.3)
    
    # Title: positioned well above the plot area (top=0.85) at y=0.95 inside figure
    title_text = fig.text(0.5, 0.95, 'Probability Current Between Stocks', 
                          ha='center', va='top', 
                          fontsize=_fs('axes.titlesize', 13),
                          fontweight='medium')
    
    # Legend: as a column to the right of the right panel
    legend_elements = [Patch(facecolor=palette[s], label=s.replace(' & ', '\x00').replace(' ', '\n').replace('\x00', ' & '), alpha=0.85) for s in sorted(palette)]
    fig.legend(handles=legend_elements, loc='center left', ncol=1,
               bbox_to_anchor=(0.89, 0.5), 
               fontsize=_fs('xtick.labelsize'),
               framealpha=0, title='Sector', title_fontsize=_fs('xtick.labelsize'), labelspacing=1.5)
    
    def _update(frame):
        res = results_dict.get(all_windows[frame])
        if res is None:
            return [im_h] + list(bar_container) + [title_text]
        
        Gamma = res.get('Gamma', np.zeros((d, d)))
        V_inf = res.get('V_inf', np.eye(d))
        Q = res.get('Q', np.zeros((d, d)))
        J_ss = Gamma @ V_inf - 0.5 * Q
        if use_norm:
            V_diag = np.diag(V_inf)
            denom = np.sqrt(np.outer(V_diag, V_diag))
            denom[denom == 0] = 1.0
            J_ss = J_ss / denom
        
        J_sorted = J_ss[np.ix_(idx, idx)]
        
        J_display = J_sorted.copy()
        J_display[np.abs(J_sorted) < thresh] = 0.0
        im_h.set_data(J_display)
        
        net_current = np.array([np.sum(J_sorted[i, :]) for i in range(d)])
        for bar, height in zip(bar_container, net_current):
            bar.set_width(height)
        
        title_text.set_text(f'Probability Current $J_{{ss}}$ Between Stocks\n Window: {window_labels[frame]}')
        
        return [im_h] + list(bar_container) + [title_text]
    
    anim = FuncAnimation(fig, _update, frames=len(all_windows), interval=250/fps, blit=False)
    
    if save_path:
        import tempfile
        import shutil
        import os
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as f:
            tmp_path = f.name
        anim.save(tmp_path, writer='ffmpeg', fps=fps, dpi=dpi,
                  extra_args=['-vcodec', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '26'])
        base_path = save_path.rsplit('.', 1)[0] if '.' in save_path else save_path
        shutil.copy(tmp_path, f'{base_path}.mp4')
        saved_size_mb = os.path.getsize(f'{base_path}.mp4') / (1024**2)
        print(f'✓ Saved: {base_path}.mp4 ({saved_size_mb:.1f} MB)')
        os.unlink(tmp_path)
    plt.close(fig)

