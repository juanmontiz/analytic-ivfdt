#!/usr/bin/env python3
"""
2_stationarity_checks.py — Step 2: Stationarity Tests and Summaries

Tests the processed time series for stationarity before model fitting.
Four tests are used in combination:
  - ADF  (Augmented Dickey-Fuller)  H0: unit root → reject = stationary
  - KPSS (Kwiatkowski et al.)       H0: stationary → fail-to-reject = stationary
  - ERS  (Elliott-Rothenberg-Stock DF-GLS)  H0: unit root → reject = stationary
  - VR   (Variance Ratio)           H0: random walk → reject = mean-reverting

A consensus is declared when ≥ 50% of available tests agree.

Functions
---------
run_stationarity_tests          — univariate: ADF / KPSS / ERS / VR + consensus
test_multivariate_stationarity  — apply to every column of a (T, N) array
create_stationarity_summary_table — build a summary DataFrame
plot_stationarity_summary       — multi-window colour-coded heatmap
save_stationarity_csv           — export combined results to CSV

Dependencies: statsmodels (optional but strongly recommended)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings

try:
    from statsmodels.tsa.stattools import adfuller, kpss
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False
    print("[WARNING] statsmodels not available — stationarity tests will be limited.")
    print("          Install with:  pip install statsmodels")

try:
    from statsmodels.tsa.stattools import phillips_perron
    HAS_PHILLIPS_PERRON = True
except ImportError:
    HAS_PHILLIPS_PERRON = False  # Removed from statsmodels >= 0.14

try:
    from statsmodels.tsa.stattools import variance_ratio
    HAS_VARIANCE_RATIO = True
except ImportError:
    HAS_VARIANCE_RATIO = False


# =============================================================================
# Helper: Dual-format figure saving
# =============================================================================

def _save_figure_png_svg(save_path, fig=None, dpi=200, save_svg=False):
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
# 2A. Core test function
# =============================================================================

def run_stationarity_tests(series, significance_level=0.05, verbose=False):
    """
    Run ADF, KPSS, and ERS stationarity tests on a univariate series.

    Returns a dict with per-test results and an 'overall' consensus.
    """
    x = np.asarray(series)
    x = x[~np.isnan(x)]

    if len(x) < 20:
        return {'error': 'Insufficient data points'}

    results = {'n_obs': len(x), 'significance_level': significance_level}

    # ADF: H0 = unit root → reject H0 (small p) means stationary
    # Score: 1 - p  (1 = strong stationarity evidence, 0 = strong unit-root evidence)
    if HAS_STATSMODELS:
        try:
            r = adfuller(x, autolag='AIC', regression='c')
            results['adf'] = {
                'statistic': r[0], 'p_value': r[1],
                'critical_values': r[4], 'lags_used': r[2],
                'stationary': r[1] < significance_level,
                'score': 1.0 - float(r[1]),
                'interpretation': 'stationary' if r[1] < significance_level else 'non-stationary',
            }
        except Exception as e:
            results['adf'] = {'error': str(e)}
    else:
        results['adf'] = {'error': 'statsmodels not available'}

    # KPSS: H0 = stationary → fail to reject (large p) means stationary
    # Score: p  (1 = strong stationarity evidence, 0 = strong rejection of H0)
    # Note: statsmodels clips KPSS p-values to [0.01, 0.10], so resolution
    # is coarser than ADF/ERS.  The score still provides a useful ordering.
    # statsmodels raises InterpolationWarning when the test statistic falls
    # outside the tabulated p-value range — expected behaviour.
    if HAS_STATSMODELS:
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='.*outside of the range.*')
                r = kpss(x, regression='c', nlags='auto')
            # statsmodels clips KPSS p-values to [0.01, 0.10]; rescale to [0, 1]
            # so the score is comparable in magnitude to ADF/ERS scores.
            kpss_score = float(np.clip((r[1] - 0.01) / (0.10 - 0.01), 0.0, 1.0))
            results['kpss'] = {
                'statistic': r[0], 'p_value': r[1],
                'lags_used': r[2], 'critical_values': r[3],
                'stationary': r[1] > significance_level,
                'score': kpss_score,
                'interpretation': 'stationary' if r[1] > significance_level else 'non-stationary',
            }
        except Exception as e:
            results['kpss'] = {'error': str(e)}
    else:
        results['kpss'] = {'error': 'statsmodels not available'}

    # PP (Phillips-Perron): H0 = unit root → small p means stationary.
    if HAS_PHILLIPS_PERRON:
        try:
            r_pp = phillips_perron(x, lags=None)
            results['pp'] = {
                'statistic': r_pp[0], 'p_value': r_pp[1],
                'lags_used': r_pp[2], 'critical_values': r_pp[3],
                'stationary': r_pp[1] < significance_level,
                'score': 1.0 - float(r_pp[1]),
                'interpretation': 'stationary' if r_pp[1] < significance_level else 'non-stationary',
            }
        except Exception as e:
            results['pp'] = {'error': str(e)}
    else:
        results['pp'] = {'error': 'statsmodels not available'}

    # ERS DF-GLS: H0 = unit root → small p means stationary.
    # statsmodels 0.14+ removed the dfgls() function.  We implement the test
    # manually following Elliott, Rothenberg & Stock (1996):
    #   1. GLS quasi-difference x and a constant regressor using cbar = -7
    #      (Table 1, constant-only model).
    #   2. OLS of quasi-differenced x on quasi-differenced constant → beta_gls.
    #   3. Remove estimated mean: x_gls = x - beta_gls.
    #   4. ADF on x_gls with regression='n' (mean already removed).
    # Lag order: BIC with Schwert (1989) upper bound floor(12*(T/100)^{1/4}).
    # AIC must NOT be used with regression='n' — it over-selects lags and
    # destroys test power.  P-values use MacKinnon's 'n'-regression tables,
    # which are asymptotically appropriate for a pre-demeaned series.
    if HAS_STATSMODELS:
        try:
            T_ers   = len(x)
            cbar    = -7.0                     # Elliott et al. (1996), Table 1
            abar    = 1.0 + cbar / T_ers
            maxlag  = int(np.floor(12.0 * (T_ers / 100.0) ** 0.25))  # Schwert (1989)

            # Quasi-difference x and the constant regressor
            xd      = np.empty(T_ers)
            xd[0]   = x[0]
            xd[1:]  = x[1:] - abar * x[:-1]
            zd      = np.ones(T_ers)
            zd[1:]  = 1.0 - abar              # quasi-differenced intercept

            # GLS estimate of the mean, then detrend.
            beta_gls = np.dot(zd, xd) / np.dot(zd, zd)
            x_gls    = x - beta_gls

            # ADF on the GLS-detrended series (no intercept/trend).
            r = adfuller(x_gls, maxlag=maxlag, autolag='BIC', regression='n')
            results['ers'] = {
                'statistic': r[0], 'p_value': r[1],
                'lags_used': r[2], 'critical_values': r[4],
                'stationary': r[1] < significance_level,
                'score': 1.0 - float(r[1]),
                'interpretation': 'stationary' if r[1] < significance_level else 'non-stationary',
            }
        except Exception as e:
            results['ers'] = {'error': str(e)}
    else:
        results['ers'] = {'error': 'statsmodels not available'}

    # Variance ratio
    if HAS_VARIANCE_RATIO:
        vr_entry = {}
        for lag in [2, 4, 8]:
            try:
                vr_stat, vr_pval = variance_ratio(x, lags=lag)
                vr_entry[f'vr_{lag}'] = vr_stat
                vr_entry[f'vr_{lag}_p'] = vr_pval
            except Exception:
                vr_entry[f'vr_{lag}'] = np.nan
                vr_entry[f'vr_{lag}_p'] = np.nan
        results['variance_ratio'] = vr_entry
    else:
        results['variance_ratio'] = {'error': 'variance_ratio not available (statsmodels >= 0.13)'}

    # Overall consensus (ADF + KPSS + ERS)
    tests_passed = 0
    tests_total  = 0
    scores       = []
    for test_name in ['adf', 'kpss', 'ers']:
        if test_name in results and 'stationary' in results[test_name]:
            tests_total += 1
            if results[test_name]['stationary']:
                tests_passed += 1
        if test_name in results and 'score' in results[test_name]:
            scores.append(results[test_name]['score'])

    consensus         = (tests_passed >= tests_total / 2) if tests_total > 0 else None
    stationarity_score = float(np.mean(scores)) if scores else np.nan
    results['overall'] = {
        'tests_passed':        tests_passed,
        'tests_total':         tests_total,
        'consensus_stationary': consensus,
        'stationarity_score':  stationarity_score,
        'confidence': 'high' if (tests_passed == tests_total or tests_passed == 0) else 'moderate',
    }

    if verbose:
        _print_stationarity_results(results)

    return results


def _print_stationarity_results(results):
    print(f"\n  N={results.get('n_obs','?')}  alpha={results.get('significance_level',0.05)}")
    for t in ['adf', 'kpss', 'ers']:
        r = results.get(t, {})
        if 'statistic' in r:
            score_str = f"  score={r['score']:.3f}" if 'score' in r else ''
            print(f"    {t.upper()}: stat={r['statistic']:.4f}, p={r['p_value']:.4f}{score_str} → {r['interpretation']}")
    o = results.get('overall', {})
    sc = o.get('stationarity_score', float('nan'))
    print(f"    Consensus: {o.get('tests_passed',0)}/{o.get('tests_total',0)}  "
          f"score={sc:.3f} → "
          f"{'STATIONARY' if o.get('consensus_stationary') else 'NON-STATIONARY'}")


# =============================================================================
# 2B. Multivariate wrapper
# =============================================================================

def test_multivariate_stationarity(data, node_names, significance_level=0.05, verbose=False):
    """
    Run stationarity tests for each column of a (T, N) array.

    Returns
    -------
    dict {node_name: results_dict}  where results_dict is from run_stationarity_tests
    """
    T, d = data.shape
    print(f"\n  Testing stationarity: {d} nodes, {T} observations each...")
    all_results = {}
    for i, name in enumerate(node_names):
        if verbose:
            print(f"\n  --- {name} ---")
        all_results[name] = run_stationarity_tests(
            data[:, i], significance_level, verbose=verbose)
    return all_results


# =============================================================================
# UNUSED — Not wired to any notebook or pipeline
# =============================================================================

def create_stationarity_summary_table(all_results, window_name=""):
    """Create a summary DataFrame of stationarity results across all nodes."""
    rows = []
    for node_name, results in all_results.items():
        row = {'Region': node_name, 'Window': window_name,
               'N': results.get('n_obs', np.nan)}
        for test_name in ['adf', 'kpss', 'ers']:
            r = results.get(test_name, {})
            if 'statistic' in r:
                row[f'{test_name}_stat']       = r['statistic']
                row[f'{test_name}_p']          = r['p_value']
                row[f'{test_name}_score']      = r.get('score', np.nan)
                row[f'{test_name}_stationary'] = r['stationary']
            else:
                row[f'{test_name}_stat']       = np.nan
                row[f'{test_name}_p']          = np.nan
                row[f'{test_name}_score']      = np.nan
                row[f'{test_name}_stationary'] = np.nan
        overall = results.get('overall', {})
        row['tests_passed']        = overall.get('tests_passed', np.nan)
        row['tests_total']         = overall.get('tests_total', np.nan)
        row['stationarity_score']  = overall.get('stationarity_score', np.nan)
        row['consensus_stationary']= overall.get('consensus_stationary', np.nan)
        row['confidence']          = overall.get('confidence', np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# 2C. Visualisation
# =============================================================================

def plot_stationarity_summary(stationarity_per_window, node_names, window_labels,
                               title="", save_path=None, dpi=200):
    """
    Multi-window stationarity heatmap.

    4 panels: ADF, KPSS, ERS, and Consensus.
    Rows = nodes, Columns = windows.
    Green = stationary, Red = non-stationary, Gray = N/A.
    """
    tests  = ['adf', 'kpss', 'ers', 'consensus']
    tlbls  = ['ADF\n(H0: unit root)', 'KPSS\n(H0: stationary)',
               'ERS DF-GLS\n(H0: unit root)', 'Consensus\n(≥50% pass)']

    n_nodes   = len(node_names)
    n_windows = len(window_labels)
    n_panels  = len(tests)

    fw = max(4 * n_panels, min(n_windows * 1.2 * n_panels, 28))
    fh = max(4, n_nodes * 0.45 + 2.5)
    fig, axes = plt.subplots(1, n_panels, figsize=(fw, fh))

    def _fill_matrix(test_key):
        # Returns a float matrix in [0, 1]; NaN where data are unavailable.
        mat = np.full((n_nodes, n_windows), np.nan)
        for w_idx, w_label in enumerate(window_labels):
            stat_res = stationarity_per_window.get(w_label, {})
            for n_idx, node in enumerate(node_names):
                node_res = stat_res.get(node, {})
                if test_key == 'consensus':
                    score = node_res.get('overall', {}).get('stationarity_score', np.nan)
                    mat[n_idx, w_idx] = score
                else:
                    tr = node_res.get(test_key, {})
                    if 'score' in tr:
                        mat[n_idx, w_idx] = tr['score']
        return mat

    import matplotlib.colors as mcolors
    cmap = plt.cm.RdYlGn
    cmap.set_bad(color='lightgray')   # NaN cells appear gray

    for ax, test_key, tlbl in zip(axes, tests, tlbls):
        mat = _fill_matrix(test_key)
        masked = np.ma.masked_invalid(mat)
        im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=1, aspect='auto')
        ax.set_yticks(range(n_nodes))
        ax.set_yticklabels(node_names, fontsize=plt.rcParams['font.size'])
        ax.set_xticks(range(n_windows))
        ax.set_xticklabels(window_labels, rotation=45, ha='right', fontsize=plt.rcParams['font.size'])
        ax.set_title(tlbl, fontsize=plt.rcParams['axes.labelsize'])
        ax.set_xlabel('Window', fontsize=plt.rcParams['font.size'])
        for i in range(n_nodes):
            for j in range(n_windows):
                v = mat[i, j]
                if np.isnan(v):
                    lbl = 'N/A'
                    color = 'dimgray'
                else:
                    lbl = f'{v:.2f}'
                    # white text on dark ends of colormap, black in the middle
                    color = 'white' if (v < 0.25 or v > 0.75) else 'black'
                ax.text(j, i, lbl, ha='center', va='center',
                        fontsize=plt.rcParams['legend.fontsize'], color=color, fontweight='bold')
        plt.colorbar(im, ax=ax, orientation='vertical', fraction=0.046, pad=0.04,
                     label='Score (0 = non-stationary, 1 = stationary)')

    plt.suptitle(title, fontsize=plt.rcParams['axes.titlesize'], y=1.01)
    plt.tight_layout()
    if save_path:
        # Remove extension if present, then save as PNG+SVG
        base_path = save_path.rsplit('.', 1)[0] if '.' in save_path else save_path
        _save_figure_png_svg(base_path, dpi=dpi)
    plt.show()


# =============================================================================
# 2D. CSV export
# =============================================================================

def save_stationarity_csv(stationarity_per_window, window_labels, save_path):
    """Save combined stationarity table across all windows to CSV."""
    all_rows = []
    for w_label in window_labels:
        if w_label in stationarity_per_window:
            tbl = create_stationarity_summary_table(
                stationarity_per_window[w_label], w_label)
            all_rows.append(tbl)
    if all_rows:
        combined = pd.concat(all_rows, ignore_index=True)
        combined.to_csv(save_path, index=False)
        print(f"  Stationarity CSV → {save_path}")
