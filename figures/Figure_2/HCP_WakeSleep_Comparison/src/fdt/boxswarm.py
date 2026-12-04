import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import scipy.stats as stats
from statsmodels.stats.multitest import multipletests

from .pvalues import compute_p_value

# ============================================================
# Generalized box-swarm-halfviolin plot function (multiple labels)
# ============================================================

def plot_half_violin_box_swarm(ax, dataset, labels,
                               y_min=None, y_max=None,
                               h_line=None,
                               box_palette=None,
                               swarm_palette=None,
                               violin_palette=None,
                               bias=0.2,
                               font_scale=1.4,
                               point_size=6,
                               plot_title='Title?',
                               y_axis_label='Y-axis label?',
                               show_p_values=True,
                               ygrid=False,
                               connect_pairs=False,
                               saveplot=False,
                               filename='filename',
                               dpi=300,
                               test_type='ranksums',
                               n_perm=10000,
                               random_state=None,
                               jitter_seed=0,
                               x_ticks_rotation=45,
                                correction='none',
                                show_effect_size=False,
                                test_pairs=None,
                                pair_test_types=None,
                                 sig_scale='pvalue',
                                 sig_position_scale=1.0,
                                 bracket_gap_factor=1.0,
                                 text_offset_gap=1.1,
                                 compact_shared=False,
                                 compact_gap_factor=3.0):
    """
    Plots a combination of half-violin, boxplot, and swarmplot for multiple groups.

    test_type:
        'ranksums', 'mannwhitney', 'ttest_ind',
        'ttest_rel', 'wilcoxon', 'perm_ind', 'perm_paired', 'perm_paired_t'

    correction : str
        'none'        - raw p-values (default, backward-compatible)
        'fdr_bh'      - Benjamini-Hochberg FDR across all tested pairs
        'bonferroni'  - Bonferroni correction across all tested pairs

    show_effect_size : bool
        If True, annotate each bracket with effect size (r=...) alongside.

    test_pairs : list of (label1, label2) tuples or None
        Subset of pairs to test. None = all C(N,2) pairs (default).

    pair_test_types : dict or None
        Per-pair override of `test_type`, keyed by (label1, label2) in either
        order, e.g. {('REST1', 'WM'): 'wilcoxon'} for a paired comparison
        within an otherwise unpaired figure. Pairs not listed use `test_type`.
        Paired tests use positional correspondence, so both groups must hold
        the same subjects in the same order.

    sig_scale : str
        'pvalue'      - asterisks encode corrected p-value tiers (default)
                        * p < 0.05
                        ** p < 0.01
                        *** p < 0.001
                        (n.s.) p >= 0.05
        'effect_size' - asterisks encode r tiers (only if p_corr < 0.05)
                        * r < 0.3  (small)
                        ** r < 0.5 (medium)
                        *** r >= 0.5 (large)

    sig_position_scale : float
        Scales the vertical position of significance annotations.
        1.0 = default (top of data). 0.8 = 80% of top (lower). 1.2 = 120% (higher).

    bracket_gap_factor : float
        Scales the vertical gap between stacked significance bracket rows.
        1.0 = default (10% of y-axis range). 1.5 = 50% wider. 0.5 = 50% narrower.

    text_offset_gap : float
        Gap between bracket baseline and asterisk text, in tick-height units.
        1.1 = default (text just above bracket top). 0 = at bracket baseline. 2.0 = higher.

    compact_shared : bool
        If True, consecutive brackets that start at the same group and get the same
        significance label are stacked tightly and labelled once, above the stack.
    compact_gap_factor : float
        Gap between brackets inside such a stack, in tick-height units.
    """
    with sns.plotting_context('notebook', font_scale=font_scale):

        n_groups = len(labels)

        # --- Color palettes ---
        def resolve_palette(palette, n):
            if palette is None:
                return sns.color_palette("deep", n)
            elif isinstance(palette, str):
                return sns.color_palette(palette, n)
            elif isinstance(palette, list):
                if len(palette) < n:
                    raise ValueError(f"Palette has fewer colors ({len(palette)}) than number of groups ({n})")
                return palette
            else:
                raise TypeError(f"Palette must be a string, list, or None, but got {type(palette)}")

        violin_palette = resolve_palette(violin_palette, n_groups)
        box_palette    = resolve_palette(box_palette,    n_groups)
        swarm_palette  = resolve_palette(swarm_palette,  n_groups)

        # --- Combine data ---
        all_data = []
        for i, (data, label) in enumerate(zip(dataset, labels)):
            df = pd.DataFrame({'value': data, 'group': i, 'label': label})
            all_data.append(df)
        df_all = pd.concat(all_data, ignore_index=True)

        # === Half-violins ===
        for i in range(n_groups):
            values = df_all[df_all['group'] == i]['value']
            parts = ax.violinplot(
                values,
                positions=[i + bias],
                showmeans=False,
                showmedians=False,
                showextrema=False,
                widths=0.6
            )
            for pc in parts['bodies']:
                pc.set_facecolor(violin_palette[i])
                pc.set_alpha(0.5)
                m = np.mean(pc.get_paths()[0].vertices[:, 0])
                # Clip to right half
                pc.get_paths()[0].vertices[:, 0] = np.clip(
                    pc.get_paths()[0].vertices[:, 0], m, np.inf
                )

        # === Boxplots (left) ===
        widths = 0.25
        for i in range(n_groups):
            values = df_all[df_all['group'] == i]['value']
            ax.boxplot(
                values,
                positions=[i - bias - widths / 2],
                widths=widths,
                patch_artist=True,
                boxprops=dict(facecolor=box_palette[i],
                              color='black', linewidth=1.5, alpha=0.5),
                medianprops=dict(color=box_palette[i], linewidth=2, alpha=1),
                whiskerprops=dict(color='black', linewidth=1.5),
                capprops=dict(color='black', linewidth=1.5),
                flierprops=dict(marker='', alpha=0)
            )

        # === Swarmplot (centered) ===
        swarm_y = []
        for i in range(n_groups):
            values = df_all[df_all['group'] == i]['value']
            swarm_y.append(values)
            # Cosmetic jitter only. Seeded separately from `random_state` and
            # per group, so the dots land in the same place on every run while
            # the permutation test below keeps whatever seeding the caller chose
            # -- seeding the jitter must not silently move any p-value.
            # Pass jitter_seed=None for the old unseeded behaviour.
            rng = np.random.default_rng(None if jitter_seed is None else jitter_seed + i)
            x_positions = rng.normal(loc=i, scale=0.03, size=len(values))
            ax.scatter(
                x_positions,
                values,
                s=point_size**2,
                color=swarm_palette[i],
                zorder=10,
                alpha=0.9
            )

        # === Optionally connect pairs between consecutive groups ===
        if connect_pairs:
            for i in range(n_groups - 1):
                if len(swarm_y[i]) == len(swarm_y[i+1]):
                    for y1, y2 in zip(swarm_y[i], swarm_y[i+1]):
                        ax.plot([i, i+1], [y1, y2],
                                color='gray', alpha=0.4, linewidth=1)
                else:
                    print(f"⚠️ Cannot connect pairs between '{labels[i]}' "
                          f"and '{labels[i+1]}': different lengths.")

        # === Significance tests ===
        results: list = []
        tick_height = float(df_all['value'].max()) * 0.01
        bracket_base_y = ax.get_ylim()[1]
        text_base_y = bracket_base_y

        if show_p_values:
            # --- Phase 1: determine pairs ---
            if test_pairs is not None:
                for lbl1, lbl2 in test_pairs:
                    if lbl1 not in labels or lbl2 not in labels:
                        raise ValueError(
                            f"test_pairs entry ({lbl1!r}, {lbl2!r}) contains label "
                            f"not in labels list: {labels}"
                        )
                pairs = list(test_pairs)
            else:
                pairs = [(labels[i], labels[j])
                         for i in range(len(labels)) for j in range(i + 1, len(labels))]

            # --- Phase 2: collect p-values (and effect sizes) ---
            _pair_tt = pair_test_types or {}
            for pair in pairs:
                g1 = df_all[df_all['label'] == pair[0]]['value']
                g2 = df_all[df_all['label'] == pair[1]]['value']
                tt = _pair_tt.get(tuple(pair), _pair_tt.get(tuple(pair[::-1]), test_type))

                if show_effect_size:
                    p_raw, es = compute_p_value(g1, g2,
                                                test_type=tt,
                                                n_perm=n_perm,
                                                random_state=random_state,
                                                return_effect_size=True)
                else:
                    p_raw = compute_p_value(g1, g2,
                                            test_type=tt,
                                            n_perm=n_perm,
                                            random_state=random_state)
                    es = None

                if np.isnan(p_raw):
                    print(f"⚠️ Could not compute p-value for pair {pair}. Skipping.")
                    continue
                results.append((pair, float(p_raw), es))

            # --- Phase 3: apply correction and annotate ---
            if results:
                raw_pvals = np.array([r[1] for r in results])
                n_tests = len(raw_pvals)

                pvals_corr = raw_pvals  # default ('none')
                if correction == 'fdr_bh':
                    _fdr = multipletests(raw_pvals, method='fdr_bh')[1]
                    pvals_corr = np.asarray(_fdr if _fdr is not None else raw_pvals)
                elif correction == 'bonferroni':
                    pvals_corr = np.minimum(raw_pvals * n_tests, 1.0)

                (miny, maxy) = ax.get_ylim()
                bracket_gap = 0.1 * (maxy - miny) * bracket_gap_factor
                bracket_base_y = maxy * sig_position_scale
                text_base_y = maxy * sig_position_scale

                sigs = []
                for idx, (pair, p_raw, es) in enumerate(results):
                    p_corr = float(pvals_corr[idx])

                    # Determine asterisks based on sig_scale
                    if sig_scale == 'effect_size' and es is not None:
                        if p_corr >= 0.05:
                            sig = '(n.s.)'
                        elif es < 0.3:
                            sig = '*'
                        elif es < 0.5:
                            sig = '**'
                        else:
                            sig = '***'
                    else:
                        if p_corr < 1e-3:
                            sig = '***'
                        elif p_corr < 0.01:
                            sig = '**'
                        elif p_corr < 0.05:
                            sig = '*'
                        else:
                            sig = '(n.s.)'
                    sigs.append(sig)

                for idx, (pair, p_raw, es) in enumerate(results):
                    sig = sigs[idx]
                    # Inside a compact stack: next bracket shares start group and label
                    stacked_next = (compact_shared and not show_effect_size
                                    and idx + 1 < len(results)
                                    and results[idx + 1][0][0] == pair[0]
                                    and sigs[idx + 1] == sig)
                    x_start = labels.index(pair[0])
                    x_end   = labels.index(pair[1])

                    # Symmetric bracket: ticks point inward from ends
                    ax.plot(
                        [x_start, x_start, x_end, x_end],
                        [bracket_base_y, bracket_base_y + tick_height,
                         bracket_base_y + tick_height, bracket_base_y],
                        color='black', lw=1.5, zorder=20
                    )
                    if stacked_next:
                        bracket_base_y += tick_height * compact_gap_factor
                        text_base_y += tick_height * compact_gap_factor
                        continue
                    text_y = text_base_y + tick_height * text_offset_gap
                    label_text = sig
                    if show_effect_size and es is not None:
                        label_text = f'{sig} [r={es:.2f}]'
                    ax.text(
                        (x_start + x_end) / 2,
                        text_y,
                        label_text,
                        ha='center', va='bottom',
                        fontsize=10 * font_scale,
                        color='black'
                    )
                    ax.set_ylim(top=text_y + tick_height * 2)
                    bracket_base_y += bracket_gap
                    text_base_y += bracket_gap

        # === Labels and formatting ===
        ax.set_xlim(-0.5 - bias / 2, n_groups - 0.5 + bias / 2)
        ax.set_xticks(range(n_groups))
        ax.set_xticklabels(labels, rotation=x_ticks_rotation, ha='right')
        ax.tick_params(axis='both', labelsize=10 * font_scale)
        ax.set_ylabel(y_axis_label)
        ax.set_title(plot_title)
        ax.set_xlabel('')

        if y_max is None:
            y_max = max(bracket_base_y, text_base_y)
        else:
            y_max = max(y_max, bracket_base_y, text_base_y)
        ax.set_ylim(y_min, y_max + 5 * tick_height)

        if h_line is not None:
            ax.axhline(h_line, color='gray', linestyle='-',
                       linewidth=2, zorder=0, alpha=0.5)

        if ygrid:
            ax.grid(axis='y')
            ax.set_axisbelow(True)

        if saveplot:
            plt.savefig(filename + '.png', bbox_inches='tight', dpi=dpi)
            plt.savefig(filename + '.pdf', bbox_inches='tight', dpi=dpi)
