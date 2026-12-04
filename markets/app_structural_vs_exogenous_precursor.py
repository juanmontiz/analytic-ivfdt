#!/usr/bin/env python3
"""Exploratory add-on to the Node-Crisis-Influence appendix -- merged into
`IVFDT_Markets_Standard_OU_windows_overlapping_Appendix_Node_Crisis_Influence.ipynb`
(Sections 5/5b) and its Markdown report (Sections 10/10b, via
`node_crisis_influence.write_markdown_report`'s `extra_sections` hook), but
kept in its own module (not folded into `node_crisis_influence.py`) because
the structural/exogenous crisis tagging below is a modeling judgment call
specific to this test, not part of the main per-node pipeline. See
`App_README_Appendix_Node_Crisis_Influence.md` Section 8 for the
documented methodology and result. Standalone test of a specific hypothesis:

    The leakage-safe "precursor" build-up in I_self (node_crisis_influence.py)
    should be visible before crises that are ENDOGENOUS to market dynamics
    (a bubble/leverage/correlation unwind that builds up gradually and could,
    in principle, be seen coming), and largely ABSENT before crises whose
    trigger is EXOGENOUS to the market (a pandemic declaration, a tariff
    announcement) -- because nothing in trailing price/FDT dynamics can
    "see" an external shock before it happens.

This script does NOT rank individual nodes (that's node_crisis_influence.py's
job). It collapses each crisis down to a handful of MARKET-WIDE numbers and
compares the two hypothesized groups:

    structural (endogenous) : Black Monday 1987, Dot-com bust, GFC 2008
    exogenous               : COVID-19 crash, 2025 Tariff Crash

Reuses node_crisis_influence.py's loader and period-splitting logic --
only the aggregation step (per-node ranking vs. market-wide signal) differs.

CAVEAT (read before citing this anywhere): 3 structural vs. 2 exogenous
crises is far too small a sample for a statistical test. Nothing below is a
p-value or a claim of significance -- it's a descriptive check of whether
the two groups separate cleanly under a handful of plausible aggregate
signals. A clean separation is suggestive, not proof; a messy one falsifies
the hypothesis outright, which is itself useful to know.
"""
import os
import sys

import numpy as np
import pandas as pd

import node_crisis_influence as nci

# Endogenous ("saw it coming, in principle") vs. exogenous ("nothing in
# market dynamics could have predicted the trigger") tag for each of
# node_crisis_influence.CRISES's five events. This is a modeling judgment
# call, not derived from data -- kept here (not in node_crisis_influence.py)
# because it's specific to this exploratory test, not the main pipeline.
CRISIS_ORIGIN = {
    'black_monday_1987': dict(
        origin='structural',
        why='Portfolio-insurance / program-trading cascade -- a mechanical '
            'feedback loop internal to market structure, no external '
            'triggering headline event.'),
    'dot_com_2000': dict(
        origin='structural',
        why='Valuation-bubble unwind -- gradual overvaluation building up '
            'over years before the crash, endogenous to pricing dynamics.'),
    'gfc_2008': dict(
        origin='structural',
        why='Leverage / credit-correlation bubble collapse (subprime unwind) '
            '-- systemic fragility that built up inside the financial '
            'system over years.'),
    'covid_2020': dict(
        origin='exogenous',
        why='Pandemic declaration -- a shock external to market dynamics; '
            'nothing in trailing price/FDT behavior could foresee a virus.'),
    'tariff_2025': dict(
        origin='exogenous',
        why='Policy/political announcement -- trigger timing is a political '
            'decision, external to market dynamics.'),
}


def aggregate_crisis_signal(window_ends, I_self_arr, crash_start, crisis_end,
                             precursor_months=6.0, baseline_months=24.0):
    """Market-wide (not per-node) precursor signal for one crisis, or None
    if this run's window range doesn't cover both a baseline and a
    precursor period for it.

    Three signals, all computed from the SAME leakage-safe precursor window
    node_crisis_influence.py already uses (windows ending before crash_start):

    aggregate_precursor_rise -- relative rise of the market-average I_self
        level itself (mean across nodes of the period mean), precursor vs.
        baseline. The systemic build-up, if any.
    breadth_positive_frac -- fraction of nodes individually showing a
        positive precursor rise. Distinguishes "a few extreme nodes drag the
        average up" from "this is a broad-based, market-wide phenomenon".
    dispersion_ratio -- cross-sectional std across nodes of the period mean,
        precursor / baseline. Rising cross-sectional dispersion before a
        transition is a classic early-warning signal in the dynamical-systems
        literature (e.g. Scheffer et al. 2009, "critical slowing down"),
        independent of whether the *average* level moves.
    """
    periods = nci.crisis_periods(window_ends, crash_start, crisis_end,
                                  precursor_months, baseline_months)
    if not (np.any(periods['baseline']) and np.any(periods['precursor'])):
        return None

    baseline_means = nci.node_period_means(I_self_arr, periods['baseline'])
    precursor_means = nci.node_period_means(I_self_arr, periods['precursor'])

    eps = 1e-12
    per_node_rise = (precursor_means - baseline_means) / (np.abs(baseline_means) + eps)

    agg_baseline = np.nanmean(baseline_means)
    agg_precursor = np.nanmean(precursor_means)
    aggregate_precursor_rise = (agg_precursor - agg_baseline) / (np.abs(agg_baseline) + eps)

    breadth_positive_frac = np.nanmean(per_node_rise > 0)

    std_baseline = np.nanstd(baseline_means)
    std_precursor = np.nanstd(precursor_means)
    dispersion_ratio = std_precursor / (std_baseline + eps)

    return dict(
        aggregate_precursor_rise=aggregate_precursor_rise,
        breadth_positive_frac=breadth_positive_frac,
        dispersion_ratio=dispersion_ratio,
        n_baseline_windows=int(periods['baseline'].sum()),
        n_precursor_windows=int(periods['precursor'].sum()),
    )


def run(npz_path, precursor_months=6.0, baseline_months=24.0,
        out_dir=None, save_plot=True):
    data = nci.load_sliding_window_results(npz_path)
    window_ends = np.asarray(data['window_ends'])
    I_self_arr = data['I_self_arr']

    rows = []
    for key, crisis in nci.CRISES.items():
        sig = aggregate_crisis_signal(window_ends, I_self_arr,
                                       crisis['crash_start'], crisis['crisis_end'],
                                       precursor_months, baseline_months)
        if sig is None:
            print(f"[skip] {crisis['label']}: outside this run's covered time range "
                  f"({window_ends.min():.2f}-{window_ends.max():.2f})")
            continue
        origin = CRISIS_ORIGIN[key]
        rows.append(dict(crisis=crisis['label'], origin=origin['origin'], **sig))

    if not rows:
        raise RuntimeError("No crisis in node_crisis_influence.CRISES falls within this run's time range.")

    df = pd.DataFrame(rows)
    pd.set_option('display.width', 120)
    print(f"\nPrecursor window {precursor_months:.1f} mo, baseline window {baseline_months:.1f} mo.\n")
    print(df.to_string(index=False))

    print("\nCAVEAT: n = {} structural vs. n = {} exogenous crises in this run -- "
          "far too small for a statistical test. What follows is descriptive "
          "only: does the ordering cleanly separate the two groups, or not."
          .format((df['origin'] == 'structural').sum(), (df['origin'] == 'exogenous').sum()))

    for metric in ['aggregate_precursor_rise', 'breadth_positive_frac', 'dispersion_ratio']:
        structural_vals = df.loc[df['origin'] == 'structural', metric]
        exogenous_vals = df.loc[df['origin'] == 'exogenous', metric]
        if len(structural_vals) == 0 or len(exogenous_vals) == 0:
            continue
        separates = structural_vals.min() > exogenous_vals.max()
        print(f"\n  {metric}: structural mean = {structural_vals.mean():.4f} "
              f"(range {structural_vals.min():.4f}-{structural_vals.max():.4f}), "
              f"exogenous mean = {exogenous_vals.mean():.4f} "
              f"(range {exogenous_vals.min():.4f}-{exogenous_vals.max():.4f}) "
              f"-- {'CLEANLY SEPARATES (all structural > all exogenous)' if separates else 'does NOT cleanly separate'}")

    if save_plot:
        import matplotlib.pyplot as plt
        from plot_config import apply_plot_config
        dpi = apply_plot_config('paper')

        metrics = ['aggregate_precursor_rise', 'breadth_positive_frac', 'dispersion_ratio']
        titles = ['Aggregate precursor rise\n(market-avg $I_{\\mathrm{self}}$, precursor vs. baseline)',
                  'Breadth\n(fraction of nodes with positive precursor rise)',
                  'Cross-sectional dispersion ratio\n(precursor std / baseline std)']
        colors = df['origin'].map({'structural': 'tab:blue', 'exogenous': 'tab:red'})

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, metric, title in zip(axes, metrics, titles):
            ax.bar(df['crisis'], df[metric], color=colors)
            ax.set_title(title)
            ax.axhline(0.0 if metric != 'breadth_positive_frac' else 0.5, color='black', lw=0.8)
            ax.tick_params(axis='x', rotation=30)
            for tick in ax.get_xticklabels():
                tick.set_ha('right')
        handles = [plt.Rectangle((0, 0), 1, 1, color='tab:blue', label='structural (endogenous)'),
                   plt.Rectangle((0, 0), 1, 1, color='tab:red', label='exogenous (external shock)')]
        fig.legend(handles=handles, loc='lower center', ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.05))
        fig.suptitle('PROVISIONAL -- structural vs. exogenous precursor signal (n too small for significance)')
        fig.tight_layout()

        if out_dir is None:
            out_dir = os.path.join(os.path.dirname(npz_path), 'Appendix_Structural_vs_Exogenous_TEST')
        os.makedirs(out_dir, exist_ok=True)
        fig_path = os.path.join(out_dir, 'test_structural_vs_exogenous_precursor.png')
        fig.savefig(fig_path, dpi=dpi, bbox_inches='tight')
        print(f'\nSaved: {fig_path}')
        plt.show()
        plt.close(fig)

        csv_path = os.path.join(out_dir, 'test_structural_vs_exogenous_precursor.csv')
        df.to_csv(csv_path, index=False)
        print(f'Saved: {csv_path}')

    return df


def markdown_section(df, precursor_months, baseline_months, fig_dir=None,
                      fig_base='test_structural_vs_exogenous_precursor'):
    """Markdown lines for embedding this test's results into the main
    Node-Crisis-Influence report (`node_crisis_influence.write_markdown_report`,
    via its `extra_sections` argument). Reports the result as `run()` computed
    it -- if the groups don't cleanly separate, this says so; it is not
    reworded to look more positive than the numbers support (see this
    module's docstring and RESUME_FROM_HERE.md for the discussion)."""
    lines = []
    a = lines.append

    a('## 10. Structural vs. exogenous precursor test (exploratory)')
    a('')
    a('**Hypothesis:** the leakage-safe precursor rise in '
      '$I_{\\mathrm{self}}$ (Section 4) should be visible before crises '
      'that build up gradually inside market dynamics '
      '(*structural/endogenous*), and largely absent before crises whose '
      'trigger is external to the market (*exogenous*) -- because nothing '
      'in trailing price/FDT dynamics can "see" an external shock before '
      'it happens. This section does **not** rank individual nodes; it '
      'collapses each crisis to market-wide signals and checks whether the '
      'two hypothesized groups separate.')
    a('')
    a(f'Precursor window {precursor_months:.1f} mo, baseline window '
      f'{baseline_months:.1f} mo (same run configuration as Sections 3-9).')
    a('')
    a('| Crisis | Origin | Why | Baseline windows | Precursor windows |')
    a('|--------|--------|-----|-------------------|--------------------|')
    for key, crisis in nci.CRISES.items():
        origin = CRISIS_ORIGIN[key]
        row = df[df['crisis'] == crisis['label']]
        if len(row):
            r = row.iloc[0]
            a(f"| {crisis['label']} | {origin['origin']} | {origin['why']} | "
              f"{r['n_baseline_windows']:.0f} | {r['n_precursor_windows']:.0f} |")
        else:
            a(f"| {crisis['label']} | {origin['origin']} | {origin['why']} | "
              f"skipped (outside run range) | — |")
    a('')
    a(nci._fmt_table(df, ['crisis', 'origin', 'aggregate_precursor_rise',
                          'breadth_positive_frac', 'dispersion_ratio']))
    a('')
    a(f"**CAVEAT:** n = {(df['origin'] == 'structural').sum()} structural vs. "
      f"n = {(df['origin'] == 'exogenous').sum()} exogenous crises in this run "
      '-- far too small a sample for a statistical test. What follows is '
      'descriptive only: does the ordering cleanly separate the two groups, '
      'or not.')
    a('')
    a('| Metric | Structural mean (range) | Exogenous mean (range) | Separates? |')
    a('|--------|--------------------------|--------------------------|------------|')
    for metric in ['aggregate_precursor_rise', 'breadth_positive_frac', 'dispersion_ratio']:
        structural_vals = df.loc[df['origin'] == 'structural', metric]
        exogenous_vals = df.loc[df['origin'] == 'exogenous', metric]
        if len(structural_vals) == 0 or len(exogenous_vals) == 0:
            a(f'| `{metric}` | — | — | not enough data |')
            continue
        separates = structural_vals.min() > exogenous_vals.max()
        a(f"| `{metric}` | {structural_vals.mean():.4f} "
          f"({structural_vals.min():.4f}-{structural_vals.max():.4f}) | "
          f"{exogenous_vals.mean():.4f} "
          f"({exogenous_vals.min():.4f}-{exogenous_vals.max():.4f}) | "
          f"{'**yes** (all structural > all exogenous)' if separates else 'no'} |")
    a('')
    if fig_dir is not None:
        png_path = os.path.join(fig_dir, f'{fig_base}.png')
        if os.path.exists(png_path):
            a(f'![Structural vs. exogenous precursor signal, per crisis]({fig_base}.png)')
        else:
            a('*(figure not saved -- re-run with `save_plot=True`)*')
        a('')
    a('**Reading this result.** A clean separation (all structural values on '
      'one side of all exogenous values, for a given metric) would support '
      'the hypothesis; a messy one falsifies it as stated, which is itself '
      'useful to know -- it is not evidence to re-tune the precursor/baseline '
      'window lengths until something separates (that would be p-hacking on '
      'n=5). Known scope issues with this specific test, identified '
      'independently of whether it separates:')
    a('')
    a('- GFC\'s actual fragility buildup (leverage / credit-correlation) '
      'plausibly took years (~2004-2007), not one fixed short precursor '
      'window -- a window-length/methodology mismatch, not necessarily '
      'evidence against the underlying mechanism.')
    a('- COVID\'s "exogenous" label is itself questionable: markets began '
      'pricing pandemic risk (rising volatility, credit spreads) in '
      'Jan/Feb 2020, before the WHO declaration and before the crash, so '
      '"nothing in market dynamics could see it coming" may be the wrong '
      'premise for that specific event, contaminating the comparison group.')
    a('')
    a('The narrower, already-working use of "precursor" -- which specific '
      'tickers moved most before one *known* crash date, within that '
      'crisis (Section 4) -- is unaffected by this section either way; '
      'what is untested here is the broader claim that the aggregate '
      'signal generalizes as a crisis-type discriminator or early-warning '
      'system.')
    a('')
    return lines


# ── Robustness check: does separation survive a sweep of precursor_months? ──
# Motivation: Section 10's result is computed at ONE precursor_months value.
# Tuning that knob until a metric separates would be p-hacking on n=5 crises
# (see markdown_section's caveats) -- the only way to tell a real effect from
# a fluke of one setting is to check whether the same separation holds across
# a range of nearby window lengths.
_SWEEP_METRICS = ['aggregate_precursor_rise', 'breadth_positive_frac', 'dispersion_ratio']
DEFAULT_SWEEP_MONTHS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]


def sweep_precursor_months(npz_path, months_grid, baseline_months=24.0):
    """Long-form DataFrame: one row per (precursor_months, crisis), same
    columns as `run()`'s per-crisis signal, computed at every value in
    `months_grid` (baseline_months held fixed)."""
    data = nci.load_sliding_window_results(npz_path)
    window_ends = np.asarray(data['window_ends'])
    I_self_arr = data['I_self_arr']

    rows = []
    for pm in months_grid:
        for key, crisis in nci.CRISES.items():
            sig = aggregate_crisis_signal(window_ends, I_self_arr,
                                           crisis['crash_start'], crisis['crisis_end'],
                                           pm, baseline_months)
            if sig is None:
                continue
            rows.append(dict(precursor_months=pm, crisis=crisis['label'],
                              origin=CRISIS_ORIGIN[key]['origin'], **sig))
    return pd.DataFrame(rows)


def _cleanly_separates(group, metric):
    s = group.loc[group['origin'] == 'structural', metric]
    e = group.loc[group['origin'] == 'exogenous', metric]
    if len(s) == 0 or len(e) == 0:
        return np.nan
    return bool(s.min() > e.max())


def sweep_separation_table(sweep_df):
    """One row per precursor_months tested: does each metric cleanly
    separate structural vs. exogenous at that window length? NaN means a
    crisis fell outside this run's window range at that setting."""
    rows = []
    for pm, g in sweep_df.groupby('precursor_months'):
        row = dict(precursor_months=pm,
                   n_structural=int((g['origin'] == 'structural').sum()),
                   n_exogenous=int((g['origin'] == 'exogenous').sum()))
        for m in _SWEEP_METRICS:
            row[m] = _cleanly_separates(g, m)
        rows.append(row)
    out = pd.DataFrame(rows).sort_values('precursor_months').reset_index(drop=True)
    out['n_separating'] = out[_SWEEP_METRICS].sum(axis=1, skipna=True)
    return out


def plot_sweep(sweep_df, current_precursor_months, save_path=None, dpi=150):
    """Per metric: structural vs. exogenous mean (line) and min-max range
    (shaded band) across the precursor_months grid, with a dashed vertical
    line at the window length actually configured in the run."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(_SWEEP_METRICS), figsize=(15, 4.5))
    for ax, metric in zip(axes, _SWEEP_METRICS):
        for origin, color in [('structural', 'tab:blue'), ('exogenous', 'tab:red')]:
            g = sweep_df[sweep_df['origin'] == origin].groupby('precursor_months')[metric]
            mean, lo, hi = g.mean(), g.min(), g.max()
            ax.plot(mean.index, mean.values, color=color, marker='o', label=origin)
            ax.fill_between(mean.index, lo.values, hi.values, color=color, alpha=0.15)
        ax.axvline(current_precursor_months, color='black', lw=0.8, ls='--',
                   label='configured PRECURSOR_MONTHS' if metric == _SWEEP_METRICS[0] else None)
        ax.set_title(metric)
        ax.set_xlabel('precursor_months')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle('Structural vs. exogenous precursor signal -- sensitivity to precursor window length')
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    return fig


def run_robustness(npz_path, current_precursor_months, baseline_months=24.0,
                    months_grid=None, out_dir=None, save_plot=True,
                    fig_base='test_structural_vs_exogenous_precursor_sweep'):
    """Sweep precursor_months over `months_grid` (default 1-12 mo, 1mo step),
    print/save whether each of the 3 metrics cleanly separates structural
    from exogenous crises at each setting, and plot mean +/- range per
    metric vs. window length with the currently configured value marked."""
    if months_grid is None:
        months_grid = DEFAULT_SWEEP_MONTHS

    sweep_df = sweep_precursor_months(npz_path, months_grid, baseline_months)
    sweep_table = sweep_separation_table(sweep_df)

    print(f"\nPrecursor-window sweep ({months_grid[0]:.1f}-{months_grid[-1]:.1f} mo, "
          f"baseline {baseline_months:.1f} mo):")
    print(sweep_table.to_string(index=False))
    for m in _SWEEP_METRICS:
        n_sep = sweep_table[m].sum(skipna=True)
        print(f"  {m}: separates at {int(n_sep)}/{len(sweep_table)} tested window lengths")

    if save_plot:
        if out_dir is None:
            out_dir = os.path.join(os.path.dirname(npz_path), 'Appendix_Structural_vs_Exogenous_TEST')
        os.makedirs(out_dir, exist_ok=True)
        fig_path = os.path.join(out_dir, f'{fig_base}.png')
        fig = plot_sweep(sweep_df, current_precursor_months, save_path=fig_path)
        print(f'Saved: {fig_path}')
        import matplotlib.pyplot as plt
        plt.show()
        plt.close(fig)

        csv_path = os.path.join(out_dir, f'{fig_base}.csv')
        sweep_table.to_csv(csv_path, index=False)
        print(f'Saved: {csv_path}')

    return sweep_df, sweep_table


def markdown_robustness_section(sweep_table, current_precursor_months, fig_dir=None,
                                 fig_base='test_structural_vs_exogenous_precursor_sweep'):
    """Markdown lines for the sweep's robustness check, appended after
    `markdown_section()`'s Section 10 output."""
    lines = []
    a = lines.append

    a('### 10b. Robustness check — sweep over precursor window length')
    a('')
    a('Section 10\'s separation result is computed at one specific '
      f'`precursor_months = {current_precursor_months:.1f}`. Tuning that '
      'single knob until a metric separates would be p-hacking on n=5 '
      'crises; the only way to tell a real effect from a fluke of one '
      'setting is to check whether the same separation holds across a '
      '*range* of nearby window lengths, not just the one currently '
      'configured.')
    a('')
    a('`yes`/`no` = whether structural and exogenous cleanly separate at '
      'that window length, in the same direction as Section 10 (all '
      'structural values on one side of all exogenous values); `—` means a '
      'crisis fell outside this run\'s window range at that setting.')
    a('')
    disp = sweep_table[['precursor_months'] + _SWEEP_METRICS + ['n_separating']].copy()
    for m in _SWEEP_METRICS:
        disp[m] = disp[m].map(lambda v: '—' if pd.isna(v) else ('yes' if v else 'no'))
    a(disp.to_markdown(index=False))
    a('')
    if fig_dir is not None:
        png_path = os.path.join(fig_dir, f'{fig_base}.png')
        if os.path.exists(png_path):
            a(f'![Precursor-window sweep: structural vs. exogenous, per metric]({fig_base}.png)')
        else:
            a('*(figure not saved)*')
        a('')
    a('**Reading this table.** A metric separating at only one or two grid '
      'points is consistent with noise, not a real effect — it would not '
      'justify picking that one setting for the headline result. A metric '
      'separating across most/all of the grid is more credible. This '
      'section reports the sweep as computed; it does not recommend '
      'adopting whichever window length happens to separate the most.')
    a('')
    return lines


if __name__ == '__main__':
    default_npz = (
        'Results_notebook_overlapping_windows_causal/TICKERS_1985_2_GICS/'
        'Windows_[12]mo_Step_[1]mo_Preproc-[global]_OU-[mle]_Varorder-[None]_GD-[True]_MULTISTART-[True]/'
        'sliding_window_12mo_step1mo.npz'
    )
    npz_path = sys.argv[1] if len(sys.argv) > 1 else default_npz
    run(npz_path)
