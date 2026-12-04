#!/usr/bin/env python3
"""Per-node influence / sensitivity / resilience profiling around financial
crises, built on top of the sliding-window OU fit already saved by
IVFDT_Markets_Standard_OU_windows_overlapping.ipynb (net_outflow_arr,
I_self_arr, perturbability_arr).

Standalone module (only depends on the saved .npz artifacts, no notebook
re-execution) -- same pattern as the existing Appendix notebook. Reads
node_names from the sliding-window npz if present (new format), else falls
back to financial_processed.npz's 'labels' (old runs, pre this addition).

Crisis onset/end dates below are the crash-span boundaries already used for
plotting in IVFDT_Markets_Standard_OU_windows_overlapping_Appendix_Financial_Crises.ipynb
(Section 5.3 crisis annotations) -- kept as a small standalone table here
rather than importing the notebook.

Each entry also carries a 'kind' tag, 'market crash' or 'financial crisis'.
The two are not synonyms: a market crash is a sharp asset-price decline in
a specific market, while a financial crisis is a systemic breakdown of the
financial system itself (bank insolvency, credit freeze, contagion), of
which a price crash is typically only a symptom. Of the five events below,
only the Global Financial Crisis meets the stricter 'financial crisis'
definition.
"""
import os
import sys

import numpy as np
import pandas as pd

# crisis_end = first close >= 1.2 x trough (bear-market end, +20 % rule; Lunde &
# Timmermann 2004 JBES filter), checked against daily closes on 2026-10-23: DJIA 18 Mar
# 1988, NASDAQ 1 Nov 2002, S&P 500 23 Mar 2009 / 8 Apr 2020 / 6 Jun 2025 (was 4 Jan 1988,
# 11 Mar 2003, 26 May 2009; see Figures_main_SM/preliminary/crisis_dates_B).
# crash_start = first trading day after the index peak (dot-com 13 Mar 2000, GFC 10 Oct
# 2007, COVID-19 20 Feb 2020, tariff 20 Feb 2025); Black Monday: 14 Oct 1987 trigger day.
# (was 11 Mar 2000, a Saturday, and 11 Oct 2007; no window changes.)
CRISES = {
    'black_monday_1987': dict(crash_start=1987.7836, crisis_end=1988.2104, label='Black Monday 1987', kind='market crash'),
    'dot_com_2000':       dict(crash_start=2000.1967, crisis_end=2002.8329, label='Dot-com bust', kind='market crash'),
    'gfc_2008':           dict(crash_start=2007.7726, crisis_end=2009.2192, label='Global Financial Crisis', kind='financial crisis'),
    'covid_2020':         dict(crash_start=2020.1366, crisis_end=2020.2685, label='COVID-19 crash', kind='market crash'),
    'tariff_2025':        dict(crash_start=2025.1370, crisis_end=2025.4274, label='2025 Tariff Crash', kind='market crash'),
}


def load_sliding_window_results(npz_path):
    """Load the sliding-window .npz plus node_names (self-describing if the
    npz has a 'node_names' key; otherwise recovered from the sibling
    financial_processed.npz saved alongside it in the same OUT_DIR)."""
    data = dict(np.load(npz_path))
    if 'node_names' in data:
        node_names = [str(s) for s in data['node_names']]
    else:
        proc_path = os.path.join(os.path.dirname(npz_path), 'financial_processed.npz')
        proc = np.load(proc_path, allow_pickle=True)
        node_names = [str(s) for s in proc['labels']]
    data['node_names'] = node_names
    return data


def _window_mask(window_ends, lo, hi):
    return (window_ends >= lo) & (window_ends < hi)


def crisis_periods(window_ends, crash_start, crisis_end, precursor_months=6.0, baseline_months=24.0):
    """Three non-overlapping periods relative to one crisis:

    baseline   -- calm reference period, well before onset.
    precursor  -- pre-onset period whose windows still END before
                  crash_start. Because each window's OU fit is estimated
                  from its own WINDOW_MONTHS of trailing data, a window
                  ending before crash_start never sees the crash at all --
                  only windows restricted this way can support an "early
                  warning" claim, since any window ending *after* onset
                  trivially looks elevated just from having crash data
                  mixed into its fit.
    crisis     -- windows ending inside [crash_start, crisis_end].
    """
    precursor_start = crash_start - precursor_months / 12.0
    baseline_start = precursor_start - baseline_months / 12.0
    return dict(
        baseline=_window_mask(window_ends, baseline_start, precursor_start),
        precursor=_window_mask(window_ends, precursor_start, crash_start),
        crisis=_window_mask(window_ends, crash_start, crisis_end),
    )


def node_period_means(arr, mask):
    """Per-node mean over the windows selected by mask; all-NaN if empty."""
    if not np.any(mask):
        return np.full(arr.shape[1], np.nan)
    return np.nanmean(arr[mask], axis=0)


def zscore_across_nodes(values):
    """Cross-sectional z-score across nodes, so crises of very different
    magnitude/duration become comparable before averaging across crises."""
    mu = np.nanmean(values)
    sd = np.nanstd(values)
    if not np.isfinite(sd) or sd < 1e-12:
        return np.full_like(values, np.nan, dtype=float)
    return (values - mu) / sd


def crisis_node_profile(window_ends, I_self_arr, perturbability_arr, net_outflow_arr,
                         crash_start, crisis_end, precursor_months=6.0, baseline_months=24.0):
    """One profile (per-node arrays) for a single crisis, or None if the
    crisis falls outside this run's covered time range."""
    periods = crisis_periods(window_ends, crash_start, crisis_end, precursor_months, baseline_months)
    if not (np.any(periods['baseline']) and np.any(periods['crisis'])):
        return None

    baseline_I = node_period_means(I_self_arr, periods['baseline'])
    precursor_I = node_period_means(I_self_arr, periods['precursor'])
    crisis_I = node_period_means(I_self_arr, periods['crisis'])
    baseline_P = node_period_means(perturbability_arr, periods['baseline'])
    crisis_P = node_period_means(perturbability_arr, periods['crisis'])
    baseline_out = node_period_means(net_outflow_arr, periods['baseline'])
    crisis_out = node_period_means(net_outflow_arr, periods['crisis'])

    eps = 1e-12
    precursor_rise = (precursor_I - baseline_I) / (np.abs(baseline_I) + eps)
    sensitivity_rise = (crisis_I - baseline_I) / (np.abs(baseline_I) + eps)
    perturb_rise = (crisis_P - baseline_P) / (np.abs(baseline_P) + eps)
    role_flip = np.sign(crisis_out) != np.sign(baseline_out)

    return dict(
        precursor_rise=precursor_rise, precursor_z=zscore_across_nodes(precursor_rise),
        sensitivity_rise=sensitivity_rise, sensitivity_z=zscore_across_nodes(sensitivity_rise),
        perturb_rise=perturb_rise, perturb_z=zscore_across_nodes(perturb_rise),
        baseline_net_outflow=baseline_out, crisis_net_outflow=crisis_out, role_flip=role_flip,
        n_baseline_windows=int(periods['baseline'].sum()),
        n_precursor_windows=int(periods['precursor'].sum()),
        n_crisis_windows=int(periods['crisis'].sum()),
    )


def _agg_score(z, sign=1.0):
    """Mean, median, and cross-crisis sign-consistency for one z-score
    array `z` (n_crises_used x n_nodes), after multiplying by `sign` (e.g.
    -1 to turn sensitivity_z into a resilience score).

    The mean is what `summarize()` has always reported; it can be pulled
    far from 0 by a single outlier crisis (e.g. a node fine in four
    crises but hit hard in one). The median is a robustness check on that.
    `consistency` is the fraction of crises (with data for that node)
    whose z-score sign agrees with the mean score's sign -- 1.0 means the
    node's score is persistent across crises, low means it's dominated by
    one atypical crisis (see the per-crisis breakdown plots, which show
    the full per-crisis picture this collapses to three numbers).
    """
    vals = sign * z
    mean = np.nanmean(vals, axis=0)
    median = np.nanmedian(vals, axis=0)
    valid = ~np.isnan(vals)
    n_valid = valid.sum(axis=0)
    same_sign = (np.sign(vals) == np.sign(mean)[None, :]) & valid
    consistency = np.divide(same_sign.sum(axis=0), n_valid,
                             out=np.full(mean.shape, np.nan), where=n_valid > 0)
    return mean, median, consistency


def summarize(node_names, profiles_by_crisis):
    """Aggregate each node's z-scores across crises with usable data, giving
    one ranking table: precursor score, sensitivity score, resilience score
    (= -sensitivity), structural perturbability, role-flip count -- each
    with a `_median` (robustness check) and `_consistency` (fraction of
    crises agreeing in sign with the mean, see `_agg_score`) companion
    column."""
    n = len(node_names)
    usable = {name: p for name, p in profiles_by_crisis.items() if p is not None}
    precursor_z = np.full((len(usable), n), np.nan)
    sensitivity_z = np.full_like(precursor_z, np.nan)
    perturb_z = np.full_like(precursor_z, np.nan)
    flips = np.zeros(n, dtype=int)
    for i, profile in enumerate(usable.values()):
        precursor_z[i] = profile['precursor_z']
        sensitivity_z[i] = profile['sensitivity_z']
        perturb_z[i] = profile['perturb_z']
        flips += profile['role_flip'].astype(int)

    precursor_mean, precursor_median, precursor_consistency = _agg_score(precursor_z)
    sensitivity_mean, sensitivity_median, sensitivity_consistency = _agg_score(sensitivity_z)
    resilience_mean, resilience_median, resilience_consistency = _agg_score(sensitivity_z, sign=-1.0)
    perturb_mean, perturb_median, perturb_consistency = _agg_score(perturb_z)

    return pd.DataFrame({
        'node': node_names,
        'precursor_score': precursor_mean,
        'precursor_score_median': precursor_median,
        'precursor_consistency': precursor_consistency,
        'sensitivity_score': sensitivity_mean,
        'sensitivity_score_median': sensitivity_median,
        'sensitivity_consistency': sensitivity_consistency,
        'resilience_score': resilience_mean,
        'resilience_score_median': resilience_median,
        'resilience_consistency': resilience_consistency,
        'perturbability_score': perturb_mean,
        'perturbability_score_median': perturb_median,
        'perturbability_consistency': perturb_consistency,
        'n_role_flips': flips,
    }), list(usable.keys())


def _fmt_table(df, cols, decimals=3, header_map=None):
    """Render `cols` of `df` as a Markdown table. `header_map`, if given,
    renames columns for display only (e.g. inserting `<br>` to wrap a long
    header onto two lines) -- pandoc's and GitHub's Markdown readers both
    turn `<br>` into a real line break inside table cells, including
    headers, so this narrows wide tables without needing raw HTML output."""
    sub = df[cols].round(decimals)
    if header_map:
        sub = sub.rename(columns=header_map)
    return sub.to_markdown(index=False)


def _image_lines(fig_dir, base_name, alt_text):
    """Markdown image link for an already-saved fig_node_*.png, or a note
    if the figure wasn't saved (SAVE_FIGS=False in the notebook run)."""
    png_path = os.path.join(fig_dir, f'{base_name}.png')
    if os.path.exists(png_path):
        return [f'![{alt_text}]({base_name}.png)', '']
    return [f'*(figure not saved — re-run the notebook with `SAVE_FIGS = True`)*', '']


def write_markdown_report(md_path, node_names, summary, profiles, crises_used, config, top_n=8,
                           extra_sections=None):
    """Write a detailed, pandoc-renderable Markdown report (LaTeX math via
    $...$ / $$...$$) documenting the node-crisis-influence run: methodology,
    per-crisis window counts, and ranked tables for all four questions plus
    the full per-node summary. Mirrors the structure and notation of
    5_README_Appendix_Node_Crisis_Influence.md, populated with this run's
    actual numbers.

    `extra_sections`, if given, is a list of markdown lines appended after
    Section 9 -- used by exploratory add-ons (e.g.
    `app_structural_vs_exogenous_precursor.markdown_section()`) that are
    specific to a standalone script, not this module, so their section text
    is generated there and only stitched in here."""
    n = len(node_names)
    fig_dir = os.path.dirname(md_path)
    lines = []
    a = lines.append

    a(f"# Node-Level Crisis Influence Report — {config['ticker_set']}")
    a('')
    a(f"**Run:** `{config['ticker_set']}`, window {config['window_months']} mo / "
      f"step {config['step_months']} mo, {config['n_windows']} windows spanning "
      f"{config['window_range'][0]:.2f}–{config['window_range'][1]:.2f} yr, "
      f"$d={n}$ nodes.")
    a('')
    a(f"**Precursor period length** $m_p = {config['precursor_months']:.1f}$ months. "
      f"**Baseline period length** $m_b = {config['baseline_months']:.1f}$ months.")
    a('')
    a('Methodology and full derivations: see '
      '`5_README_Appendix_Node_Crisis_Influence.md`. This report gives the '
      'same equations alongside this run\'s results.')
    a('')
    a('---')
    a('')

    a('## 1. Crises used')
    a('')
    a('A crisis is used in the summary below only if this run\'s window range '
      'covers at least one `baseline` window and one `crisis` window (Section 3 '
      'of the methodology). For each crisis $(t_0, t_1)$, windows are split into '
      'three disjoint periods by window-end date $w_n$:')
    a('')
    a(r'$$\text{precursor start} = t_0 - m_p/12, \qquad '
      r'\text{baseline start} = t_0 - m_p/12 - m_b/12$$')
    a('')
    a('| Period | Window-end range | Purpose |')
    a('|--------|------------------|---------|')
    a(r'| `baseline` | $[\text{baseline start},\ \text{precursor start})$ | Calm reference level |')
    a(r'| `precursor` | $[\text{precursor start},\ t_0)$ | Pre-crash behavior (leakage-safe: windows end before $t_0$) |')
    a(r'| `crisis` | $[t_0,\ t_1)$ | Crash-to-recovery behavior |')
    a('')

    rows = []
    for key, crisis in CRISES.items():
        p = profiles.get(key)
        if p is None:
            rows.append((crisis['label'], crisis['kind'], f"{crisis['crash_start']:.4f}", f"{crisis['crisis_end']:.4f}",
                         'skipped (outside run range)', '—', '—', '—'))
        else:
            rows.append((crisis['label'], crisis['kind'], f"{crisis['crash_start']:.4f}", f"{crisis['crisis_end']:.4f}",
                         'used', str(p['n_baseline_windows']), str(p['n_precursor_windows']),
                         str(p['n_crisis_windows'])))
    a('| Crisis | Kind | $t_0$ | $t_1$ | Status | Baseline windows | Precursor windows | Crisis windows |')
    a('|--------|------|-------|-------|--------|-------------------|--------------------|------------------|')
    for r in rows:
        a('| ' + ' | '.join(r) + ' |')
    a('')
    used_labels = [CRISES[k]['label'] for k in crises_used]
    a(f"**Crises used in the summary below:** {', '.join(used_labels) if used_labels else 'none'}.")
    a('')
    a('---')
    a('')

    a('## 2. Where $I_{\\mathrm{self}}$, $\\chi_\\infty$, $\\phi$ come from')
    a('')
    a('`I_self_arr`, `perturbability_arr` and `net_outflow_arr` are not raw '
      'outputs of the OU fit — they are per-node scalars extracted, one '
      'value per window $n$, from three $(d \\times d)$ matrices already '
      'computed for that window by the main sliding-window notebook '
      '(`5_ivfdt_core.py`), from the window\'s fitted drift matrix '
      '$\\Gamma[n]$, noise covariance $Q[n]$, and stationary covariance '
      '$V_\\infty[n]$:')
    a('')
    a('1. **Variance-normalised IV-FDT matrix**, `compute_variance_normalized_ivfdt()`:')
    a('')
    a(r'   $$I_{\mathrm{var}}[n] = D[n]^{-1/2}\Bigl(V_\infty[n] - \tfrac{1}{2}\Gamma[n]^{-1}Q[n]\Bigr)D[n]^{-1/2}, '
      r'\qquad D[n] = \operatorname{diag}\bigl(V_\infty[n]\bigr)$$')
    a('')
    a(r'   $I_{\mathrm{self}}[n,i] := I_{\mathrm{var}}[n]_{ii}$ (diagonal entry) — how far node '
      r'$i$\'s own auto-response deviates from the fluctuation-dissipation prediction, this window.')
    a('2. **Antisymmetric (directional) part**, `decompose_symmetric_antisymmetric()`:')
    a('')
    a(r'   $$I_{\mathrm{anti}}[n] = \tfrac{1}{2}\bigl(I_{\mathrm{var}}[n] - I_{\mathrm{var}}[n]^{\mathsf T}\bigr)$$')
    a('')
    a(r'   $\phi[n,i] := \sum_j I_{\mathrm{anti}}[n]_{ij}$ (row sum) — net directional FDT-violation flow '
      r'out of node $i$ into the rest of the system this window; $I_{\mathrm{anti}}[n]_{ij} > 0$ '
      r'means $i \to j$ ("$i$ drives $j$").')
    a('3. **Static susceptibility**, `compute_perturbability_map()`:')
    a('')
    a(r'   $$\chi_\infty[n] = \Gamma[n]^{-1}$$')
    a('')
    a(r'   $\chi_\infty[n,i] := \sum_j \chi_\infty[n]_{ji}$ (column sum) — total system-wide response '
      r'to a unit forcing applied at node $i$ alone; a structural property of $\Gamma[n]$, independent '
      r'of $Q[n]$ and of the realized trajectory.')
    a('')
    a('All three are computed once per window by `compute_node_metrics()` in the main notebook and '
      'saved into the sliding-window `.npz`. This module only reads those three saved '
      '$(N_w \\times d)$ arrays — it does not recompute $\\Gamma$, $Q$, or $V_\\infty$.')
    a('')
    a('---')
    a('')

    a('## 3. Per-node, per-crisis scores')
    a('')
    a('For each node $i$, period $P$, and array $X \\in \\{I_{\\mathrm{self}}, '
      '\\chi_\\infty, \\phi\\}$ (Section 2), the period mean is')
    a('')
    a(r'$$\bar{X}^{P}[i] = \frac{1}{|P|}\sum_{n \in P} X[n,i]$$')
    a('')
    a('from which three relative-change scores are derived '
      r'(with $\varepsilon = 10^{-12}$):')
    a('')
    a(r'$$\text{precursor\_rise}[i] = \frac{\bar{I}_{\mathrm{self}}^{\text{precursor}}[i] - \bar{I}_{\mathrm{self}}^{\text{baseline}}[i]}{|\bar{I}_{\mathrm{self}}^{\text{baseline}}[i]| + \varepsilon}$$')
    a('')
    a(r'$$\text{sensitivity\_rise}[i] = \frac{\bar{I}_{\mathrm{self}}^{\text{crisis}}[i] - \bar{I}_{\mathrm{self}}^{\text{baseline}}[i]}{|\bar{I}_{\mathrm{self}}^{\text{baseline}}[i]| + \varepsilon}$$')
    a('')
    a(r'$$\text{perturb\_rise}[i] = \frac{\bar{\chi}_\infty^{\text{crisis}}[i] - \bar{\chi}_\infty^{\text{baseline}}[i]}{|\bar{\chi}_\infty^{\text{baseline}}[i]| + \varepsilon}$$')
    a('')
    a('and a boolean role-flip flag from the sign of the net-outflow mean:')
    a('')
    a(r'$$\text{role\_flip}[i] = \left[\operatorname{sign}\bigl(\bar{\phi}^{\text{crisis}}[i]\bigr) \neq \operatorname{sign}\bigl(\bar{\phi}^{\text{baseline}}[i]\bigr)\right]$$')
    a('')
    a('Each rise is z-scored across nodes within one crisis, then averaged '
      'across every crisis used, giving the four final scores '
      '(`precursor_score`, `sensitivity_score`, `resilience_score = '
      '-sensitivity_score`, `perturbability_score`) and the role-flip count '
      '`n_role_flips` used throughout this report. Each score also carries a '
      '`_median` companion (median instead of mean across crises, a '
      'robustness check) and a `_consistency` companion (fraction of crises '
      'agreeing in sign with the mean score, `1.0` = persistent across '
      'every crisis used, low = one atypical crisis is driving the mean) — '
      'both shown in the tables below alongside the mean.')
    a('')
    a('**Sign convention.** All four scores are cross-sectional z-scores: '
      'zero is "average node in that crisis", not "no change" in absolute '
      'terms. A score\'s sign says whether the node moved *more or less '
      'than its peers*, not whether it moved at all.')
    a('')
    a('| Score | > 0 means | < 0 means |')
    a('|-------|-----------|-----------|')
    a(r'| `precursor_score` | $I_{\mathrm{self}}$ rose *more* than the cross-sectional average before the crash — anomalous pre-crash build-up, a precursor candidate | rose *less* than average (or fell) — no anomalous pre-crash rise, not a precursor candidate |')
    a(r'| `sensitivity_score` | $I_{\mathrm{self}}$ rose *more* than average once the crisis hit — hit harder than peers, more sensitive | rose *less* than average (or fell) — comparatively unaffected/calm during the crisis |')
    a(r'| `resilience_score` (`= -sensitivity_score`) | `sensitivity_score` was negative there — $I_{\mathrm{self}}$ rose *less* than average (or fell) during the crisis — above-average resilience | `sensitivity_score` was positive there — $I_{\mathrm{self}}$ rose *more* than average during the crisis — below-average resilience (more fragile than peers) |')
    a(r"| `perturbability_score` | structural susceptibility $\chi_\infty$ rose *more* than average during crises — became more structurally exposed to perturbations from other nodes than peers | rose *less* than average (or fell) — structurally more insulated from other nodes' perturbations than the average node |")
    a('')
    a('In short: the sign says above/below cross-sectional average for that '
      'quantity, only meaningful relative to the other nodes in the same '
      'crisis — never an absolute floor or ceiling, and never "no effect" '
      'at exactly zero either (zero just means "average node").')
    a('')
    a('---')
    a('')

    a('## 4. Precursor tickers')
    a('')
    a('Nodes ranked by `precursor_score` (descending): highest = largest '
      'pre-crash anomalous rise in $I_{\\mathrm{self}}$, in windows that '
      'provably cannot yet contain crash data.')
    a('')
    top_precursor = summary.sort_values('precursor_score', ascending=False).head(top_n)
    a(_fmt_table(top_precursor, ['node', 'precursor_score', 'precursor_score_median', 'precursor_consistency']))
    a('')
    lines.extend(_image_lines(fig_dir, 'fig_node_01b_precursors_breakdown',
                               f'Top {top_n} precursor candidates — mean (background) vs. per-crisis breakdown'))

    a('## 5. Resilient tickers')
    a('')
    a('Nodes ranked by `resilience_score` (descending): highest = smallest '
      '(or most negative) crisis-period rise in $I_{\\mathrm{self}}$.')
    a('')
    top_resilient = summary.sort_values('resilience_score', ascending=False).head(top_n)
    a(_fmt_table(top_resilient, ['node', 'resilience_score', 'resilience_score_median', 'resilience_consistency']))
    a('')
    lines.extend(_image_lines(fig_dir, 'fig_node_02b_resilient_breakdown',
                               f'Top {top_n} most resilient tickers — mean (background) vs. per-crisis breakdown'))

    a('## 6. Sensitive tickers')
    a('')
    a('Nodes ranked by `sensitivity_score` (descending): highest = largest '
      'crisis-period rise in own realized FDT-violation $I_{\\mathrm{self}}$ '
      '— the same ranking as Section 5, read from the opposite end.')
    a('')
    top_sensitive = summary.sort_values('sensitivity_score', ascending=False).head(top_n)
    a(_fmt_table(top_sensitive, ['node', 'sensitivity_score', 'sensitivity_score_median', 'sensitivity_consistency']))
    a('')
    lines.extend(_image_lines(fig_dir, 'fig_node_03b_sensitive_perturb_breakdown',
                               f'Top {top_n} crisis-sensitive (left) and structurally perturbable (right) tickers '
                               '— mean (background) vs. per-crisis breakdown'))

    a('## 7. Perturbable tickers')
    a('')
    a('Nodes ranked by `perturbability_score` (descending): highest = '
      'largest crisis-period rise in structural susceptibility '
      '$\\chi_\\infty$ to perturbations from other nodes (Section 2), '
      'independent of any single crisis. Distinct from Section 6: this '
      'reflects structural leverage from $\\Gamma$ alone, not node $i$\'s '
      'own realized FDT-violation.')
    a('')
    top_perturb = summary.sort_values('perturbability_score', ascending=False).head(top_n)
    a(_fmt_table(top_perturb, ['node', 'perturbability_score', 'perturbability_score_median', 'perturbability_consistency']))
    a('')

    a('## 8. Source/sink role flips')
    a('')
    a('`net_outflow_arr` is signed: positive means a node is a net *source* '
      'of FDT-violating flow, negative a net *sink*. `n_role_flips` counts, '
      'across the crises used, how many times a node\'s baseline-period sign '
      'differs from its crisis-period sign — '
      f"**maximum possible value in this run is {len(crises_used)}** "
      f"(number of crises used, Section 1).")
    a('')
    flips = summary[summary['n_role_flips'] > 0].sort_values('n_role_flips', ascending=False).head(top_n)
    if len(flips):
        a(_fmt_table(flips, ['node', 'n_role_flips'], decimals=0))
    else:
        a('No nodes flipped source/sink role in any crisis used in this run.')
    a('')
    lines.extend(_image_lines(fig_dir, 'fig_node_04_role_flips',
                               'Nodes flipping source/sink role across crises'))
    a('---')
    a('')

    a('## 9. Full summary table')
    a('')
    a('All nodes, sorted by `sensitivity_score` (descending):')
    a('')
    full = summary.sort_values('sensitivity_score', ascending=False).reset_index(drop=True)
    _full_header_map = {
        'precursor_score': 'precursor<br>score',
        'precursor_consistency': 'precursor<br>consistency',
        'sensitivity_score': 'sensitivity<br>score',
        'sensitivity_consistency': 'sensitivity<br>consistency',
        'resilience_score': 'resilience<br>score',
        'resilience_consistency': 'resilience<br>consistency',
        'perturbability_score': 'perturbability<br>score',
        'perturbability_consistency': 'perturbability<br>consistency',
        'n_role_flips': 'n_role<br>flips',
    }
    a(_fmt_table(full, ['node', 'precursor_score', 'precursor_consistency',
                         'sensitivity_score', 'sensitivity_consistency',
                         'resilience_score', 'resilience_consistency',
                         'perturbability_score', 'perturbability_consistency',
                         'n_role_flips'], header_map=_full_header_map))
    a('')

    if extra_sections:
        a('---')
        a('')
        lines.extend(extra_sections)

    with open(md_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return md_path


def run(npz_path, precursor_months=6.0, baseline_months=24.0, top_n=5):
    data = load_sliding_window_results(npz_path)
    window_ends = np.asarray(data['window_ends'])
    node_names = data['node_names']

    profiles = {}
    for name, crisis in CRISES.items():
        profile = crisis_node_profile(
            window_ends, data['I_self_arr'], data['perturbability_arr'], data['net_outflow_arr'],
            crisis['crash_start'], crisis['crisis_end'], precursor_months, baseline_months,
        )
        profiles[name] = profile
        if profile is None:
            print(f"[skip] {crisis['label']}: outside this run's covered time range "
                  f"({window_ends.min():.2f}-{window_ends.max():.2f})")
        else:
            print(f"[ok]   {crisis['label']}: "
                  f"{profile['n_baseline_windows']} baseline / "
                  f"{profile['n_precursor_windows']} precursor / "
                  f"{profile['n_crisis_windows']} crisis windows")

    summary, crises_used = summarize(node_names, profiles)
    if not crises_used:
        raise RuntimeError('No crisis in CRISES falls within this run\'s time range.')
    print(f"\nCrises used in summary: {[CRISES[k]['label'] for k in crises_used]}\n")

    print(f"Top {top_n} precursor candidates (rise before crash, avg z-score across crises):")
    print(summary.sort_values('precursor_score', ascending=False).head(top_n).to_string(index=False))

    print(f"\nTop {top_n} most sensitive to crises (largest I_self rise during crisis):")
    print(summary.sort_values('sensitivity_score', ascending=False).head(top_n).to_string(index=False))

    print(f"\nTop {top_n} most resilient to crises (smallest/negative I_self rise during crisis):")
    print(summary.sort_values('resilience_score', ascending=False).head(top_n).to_string(index=False))

    print(f"\nTop {top_n} structurally most perturbable during crises (susceptibility rise):")
    print(summary.sort_values('perturbability_score', ascending=False).head(top_n).to_string(index=False))

    flips = summary[summary['n_role_flips'] > 0].sort_values('n_role_flips', ascending=False)
    if len(flips):
        print(f"\nNodes that flip source/sink role (net_outflow sign) in >=1 crisis:")
        print(flips[['node', 'n_role_flips']].to_string(index=False))

    return summary, profiles


if __name__ == '__main__':
    default_npz = (
        'Results_notebook_overlapping_windows_causal/TICKERS_1985_2_GICS/'
        'Windows_[24]mo_Step_[1]mo_Preproc-[global]_OU-[mle]_Varorder-[None]_GD-[True]_MULTISTART-[True]/'
        'sliding_window_24mo_step1mo.npz'
    )
    npz_path = sys.argv[1] if len(sys.argv) > 1 else default_npz
    run(npz_path)
