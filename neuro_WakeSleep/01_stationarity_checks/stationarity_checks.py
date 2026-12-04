import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def run_stationarity_tests(series, significance_level=0.05, verbose=False,
                           include_kpss=False):
    """Run ADF, ERS, and PP on a single univariate series.

    Parameters
    ----------
    series : 1-D array-like
        Univariate time series (NaNs are dropped).
    significance_level : float, default=0.05
        Significance level for all three tests.
    verbose : bool, default=False
        If True, print a formatted one-line result summary.
    include_kpss : bool, default=False
        If True, also run KPSS (excluded by default for fMRI; see §2.2 in README).

    Returns
    -------
    dict
        Dictionary with keys: 'n_obs', 'significance_level', 'adf', 'kpss'
        (if include_kpss=True), 'ers', 'pp', 'variance_ratio', 'overall'.
        If fewer than 20 observations, returns {'error': 'Insufficient data points'}.
    """
    from statsmodels.tsa.stattools import adfuller, kpss
    from statsmodels.tools.sm_exceptions import InterpolationWarning

    series = np.asarray(series, dtype=float)
    series = series[~np.isnan(series)]

    if len(series) < 20:
        return {'error': 'Insufficient data points'}

    T = len(series)
    result = {'n_obs': T, 'significance_level': significance_level}

    # --- ADF ---
    adf_out = adfuller(series, regression='c', autolag='AIC')
    adf_p = float(adf_out[1])
    adf_stat = float(adf_out[0])
    adf_lags = int(adf_out[2])
    adf_cv = {str(k): float(v) for k, v in adf_out[4].items()}
    adf_stationary = adf_p < significance_level
    adf_score = float(np.clip(1.0 - adf_p, 0.0, 1.0))

    result['adf'] = {
        'statistic': adf_stat,
        'p_value': adf_p,
        'lags_used': adf_lags,
        'critical_values': adf_cv,
        'stationary': adf_stationary,
        'score': adf_score,
        'interpretation': 'Stationary' if adf_stationary else 'Non-stationary'
    }

    # --- KPSS (optional — excluded by default; see README §2.2) ---
    if include_kpss:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', InterpolationWarning)
                kpss_out = kpss(series, regression='c', nlags='auto')
            kpss_stat = float(kpss_out[0])
            kpss_p = float(kpss_out[1])
            kpss_lags = int(kpss_out[2])
            kpss_cv = {str(k): float(v) for k, v in kpss_out[3].items()}
            kpss_stationary = kpss_p > significance_level
            # KPSS p-values are bounded by the lookup table to [0.01, 0.10];
            # normalize within that range so 0=non-stationary, 1=stationary.
            kpss_score = float(np.clip((kpss_p - 0.01) / (0.10 - 0.01), 0.0, 1.0))

            result['kpss'] = {
                'statistic': kpss_stat,
                'p_value': kpss_p,
                'lags_used': kpss_lags,
                'critical_values': kpss_cv,
                'stationary': kpss_stationary,
                'score': kpss_score,
                'interpretation': 'Stationary' if kpss_stationary else 'Non-stationary'
            }
        except Exception as e:
            result['kpss'] = {'error': str(e)}

    # --- ERS (DF-GLS) ---
    try:
        c_bar = -7.0
        a_bar = 1.0 + c_bar / T

        x_tilde = np.empty(T)
        x_tilde[0] = series[0]
        x_tilde[1:] = series[1:] - a_bar * series[:-1]

        z_tilde = np.full(T, 1.0 - a_bar)
        z_tilde[0] = 1.0

        beta_gls = np.dot(z_tilde, x_tilde) / np.dot(z_tilde, z_tilde)
        x_gls = series - beta_gls

        pmax = int(np.floor(12.0 * (T / 100.0) ** 0.25))
        pmax = min(pmax, T - 2)

        ers_out = adfuller(x_gls, regression='n', maxlag=pmax, autolag='BIC')
        ers_p = float(ers_out[1])
        ers_stat = float(ers_out[0])
        ers_lags = int(ers_out[2])
        ers_cv = {str(k): float(v) for k, v in ers_out[4].items()}
        ers_stationary = ers_p < significance_level
        ers_score = float(np.clip(1.0 - ers_p, 0.0, 1.0))

        result['ers'] = {
            'statistic': ers_stat,
            'p_value': ers_p,
            'lags_used': ers_lags,
            'critical_values': ers_cv,
            'stationary': ers_stationary,
            'score': ers_score,
            'interpretation': 'Stationary' if ers_stationary else 'Non-stationary'
        }
    except Exception as e:
        result['ers'] = {'error': str(e)}

    # --- Phillips-Perron (PP) ---
    # Non-parametric autocorrelation correction via Newey-West; genuinely
    # independent from ADF/ERS because it uses a different approach to handle
    # autocorrelation (kernel-based long-run variance vs parametric lag augmentation).
    # Reference: Phillips & Perron (1988), Biometrika 75, 335-346.
    try:
        from statsmodels.tsa.adfvalues import mackinnonp, mackinnoncrit

        pp_n = T - 1                        # effective sample after differencing
        pp_dy = np.diff(series)             # Δy_t
        pp_ylag = series[:-1]               # y_{t-1}

        # OLS: Δy_t = μ + ρ*y_{t-1} + ε_t  (0 augmentation lags)
        pp_X = np.column_stack([np.ones(pp_n), pp_ylag])
        pp_beta = np.linalg.lstsq(pp_X, pp_dy, rcond=None)[0]
        pp_resid = pp_dy - pp_X @ pp_beta

        # Biased variance (consistent with standard PP formulation)
        pp_s2 = np.sum(pp_resid ** 2) / pp_n
        pp_s = np.sqrt(pp_s2)

        # OLS t-statistic using biased se
        pp_ylag_c = pp_ylag - pp_ylag.mean()
        pp_Sxx = np.sum(pp_ylag_c ** 2)
        pp_se = pp_s / np.sqrt(pp_Sxx)
        pp_t0 = pp_beta[1] / pp_se

        # Newey-West long-run variance, Bartlett kernel
        # λ² = γ₀ + 2·Σ w_j·γ_j  where w_j = 1 - j/(bw+1)
        pp_bw = max(1, int(np.floor(4.0 * (pp_n / 100.0) ** 0.25)))
        pp_lrv = pp_s2   # γ₀
        for _j in range(1, pp_bw + 1):
            _wj = 1.0 - _j / (pp_bw + 1.0)
            pp_lrv += 2.0 * _wj * np.dot(pp_resid[_j:], pp_resid[:-_j]) / pp_n
        pp_lam = np.sqrt(max(pp_lrv, 1e-20))

        # PP Z_t statistic
        # Z_t = (σ/λ)·t₀ - (λ²-σ²)/(2λσ) · n/√S_xx
        # Reduces to t₀ when λ=σ (no autocorrelation).
        pp_Zt = ((pp_s / pp_lam) * pp_t0
                 - (pp_lrv - pp_s2) / (2.0 * pp_lam * pp_s)
                 * pp_n / np.sqrt(pp_Sxx))

        # P-value: same asymptotic distribution as ADF (MacKinnon 1994)
        pp_p = float(np.clip(mackinnonp(pp_Zt, regression='c', N=1), 0.0, 1.0))
        try:
            _pp_cv = mackinnoncrit(1, 'c', pp_n)
            pp_cv = {'1%': float(_pp_cv[0]), '5%': float(_pp_cv[1]), '10%': float(_pp_cv[2])}
        except Exception:
            pp_cv = {}

        pp_stationary = pp_p < significance_level
        pp_score = float(np.clip(1.0 - pp_p, 0.0, 1.0))

        result['pp'] = {
            'statistic': float(pp_Zt),
            'p_value': pp_p,
            'bandwidth': pp_bw,
            'critical_values': pp_cv,
            'stationary': pp_stationary,
            'score': pp_score,
            'interpretation': 'Stationary' if pp_stationary else 'Non-stationary'
        }
    except Exception as e:
        result['pp'] = {'error': str(e)}

    # --- Variance Ratio (supplementary) ---
    try:
        from statsmodels.tsa.stattools import variance_ratio
        vr_result = {}
        for lag in [2, 4, 8]:
            try:
                vr_out = variance_ratio(series, lags=lag)
                vr_result[f'vr_{lag}'] = float(vr_out.vr)
                vr_result[f'vr_{lag}_p'] = float(vr_out.pvalue)
            except Exception:
                pass
        result['variance_ratio'] = vr_result if vr_result else {'error': 'Could not compute'}
    except Exception:
        result['variance_ratio'] = {'error': 'variance_ratio not available'}

    # --- Consensus ---
    # KPSS is excluded from consensus: its assumption of weakly autocorrelated
    # innovations is violated by fMRI BOLD (strong autocorrelation, 1/f noise),
    # causing systematic over-rejection of stationarity. ADF, ERS, and PP model
    # autocorrelation explicitly (augmented lags or Newey-West) and are appropriate.
    test_keys = ['adf', 'ers', 'pp']
    passed = 0
    total = 0
    scores = []
    for t in test_keys:
        if t in result and 'error' not in result[t]:
            total += 1
            if result[t]['stationary']:
                passed += 1
            scores.append(result[t]['score'])

    if total > 0:
        consensus = passed / total >= 0.5
        stationarity_score = float(np.mean(scores))
        if passed == total or passed == 0:
            confidence = 'high'
        else:
            confidence = 'moderate'
    else:
        consensus = None
        stationarity_score = None
        confidence = None

    result['overall'] = {
        'tests_passed': passed,
        'tests_total': total,
        'consensus_stationary': consensus,
        'stationarity_score': stationarity_score,
        'confidence': confidence
    }

    if verbose:
        adf_s = result['adf'].get('interpretation', '?')
        ers_s = result['ers'].get('interpretation', '?')
        pp_s = result['pp'].get('interpretation', '?')
        kpss_str = ''
        if 'kpss' in result:
            kpss_s = result['kpss'].get('interpretation', '?')
            kpss_str = f"KPSS: {kpss_s:15s}  "
        print(f"  n_obs={T:4d}  ADF: {adf_s:15s} (p={adf_p:.4f})  "
              f"{kpss_str}"
              f"ERS: {ers_s:15s}  "
              f"PP: {pp_s:15s}  "
              f"consensus={consensus}  score={stationarity_score:.3f}")

    return result


def test_multivariate_stationarity(data, node_names, significance_level=0.05, verbose=False,
                                   include_kpss=False):
    """Apply run_stationarity_tests to every column of a (T, N) array.

    Parameters
    ----------
    data : (T, N) ndarray
        Multivariate time series.
    node_names : list of str
        Name for each column.
    significance_level : float, default=0.05
        Forwarded to run_stationarity_tests.
    verbose : bool, default=False
        Print per-node results.
    include_kpss : bool, default=False
        Forwarded to run_stationarity_tests.

    Returns
    -------
    dict
        Mapping each node name to its run_stationarity_tests result dict.
    """
    data = np.asarray(data)
    assert data.ndim == 2, "data must be (T, N)"
    T, N = data.shape
    assert len(node_names) == N, f"{len(node_names)} names for {N} columns"

    all_results = {}
    for i, name in enumerate(node_names):
        all_results[name] = run_stationarity_tests(
            data[:, i], significance_level=significance_level, verbose=verbose,
            include_kpss=include_kpss
        )
    return all_results


def create_stationarity_summary_table(all_results, window_name=""):
    """Convert all_results dict to a flat pandas DataFrame (one row per node).

    Parameters
    ----------
    all_results : dict
        Output of test_multivariate_stationarity.
    window_name : str, default=""
        Label for the 'Window' column.

    Returns
    -------
    pd.DataFrame
        Columns: Region, Window, N, adf_stat, adf_p, adf_score, adf_stationary,
        kpss_stat, kpss_p, kpss_score, kpss_stationary, ers_stat, ers_p,
        ers_score, ers_stationary, tests_passed, tests_total,
        stationarity_score, consensus_stationary, confidence.
    """
    rows = []
    for region, res in all_results.items():
        if 'error' in res:
            continue
        row = {
            'Region': region,
            'Window': window_name,
            'N': res.get('n_obs'),
        }
        for test_name in ['adf', 'kpss', 'ers', 'pp']:
            t = res.get(test_name, {})
            if 'error' not in t:
                row[f'{test_name}_stat'] = t.get('statistic')
                row[f'{test_name}_p'] = t.get('p_value')
                row[f'{test_name}_score'] = t.get('score')
                row[f'{test_name}_stationary'] = t.get('stationary')
            else:
                row[f'{test_name}_stat'] = np.nan
                row[f'{test_name}_p'] = np.nan
                row[f'{test_name}_score'] = np.nan
                row[f'{test_name}_stationary'] = np.nan
        ov = res.get('overall', {})
        row['tests_passed'] = ov.get('tests_passed')
        row['tests_total'] = ov.get('tests_total')
        row['stationarity_score'] = ov.get('stationarity_score')
        row['consensus_stationary'] = ov.get('consensus_stationary')
        row['confidence'] = ov.get('confidence')
        rows.append(row)

    cols = [
        'Region', 'Window', 'N',
        'adf_stat', 'adf_p', 'adf_score', 'adf_stationary',
        'kpss_stat', 'kpss_p', 'kpss_score', 'kpss_stationary',
        'ers_stat', 'ers_p', 'ers_score', 'ers_stationary',
        'pp_stat', 'pp_p', 'pp_score', 'pp_stationary',
        'tests_passed', 'tests_total', 'stationarity_score',
        'consensus_stationary', 'confidence'
    ]
    df = pd.DataFrame(rows, columns=cols)
    for c in cols[2:]:
        if c not in df.columns:
            df[c] = np.nan
    return df[cols]


def plot_stationarity_summary(stationarity_per_window, node_names, window_labels,
                              title="", save_path=None, dpi=300, include_kpss=False):
    """Produce a colour-coded heatmap (4 panels, or 5 with include_kpss=True).

    Panels: ADF score, [KPSS score if include_kpss], PP score, ERS score,
    consensus score. Rows = nodes, columns = analysis windows.
    Cells coloured on a red-yellow-green scale 0 (non-stationary) to 1 (stationary);
    missing data in light gray.  Numeric scores annotated when matrix is small.

    Parameters
    ----------
    stationarity_per_window : dict
        {window_label: all_results} from test_multivariate_stationarity.
    node_names : list of str
        Row labels.
    window_labels : list of str
        Column labels (must match keys in stationarity_per_window).
    title : str, default=""
        Figure super-title.
    save_path : str or None, default=None
        If given, save the figure to this path at given dpi.
    dpi : int, default=200
        Output resolution when saving.
    include_kpss : bool, default=False
        If True, add a KPSS Score panel (between ADF and PP, matching the
        climate/markets pipeline's panel order). KPSS is reference-only —
        excluded from the 'overall'/consensus score regardless of this flag
        (see README §2.2 for why) — this only controls whether it's *shown*.
    """
    if include_kpss:
        tests = ['adf', 'kpss', 'pp', 'ers', 'overall']
        panel_titles = ['ADF Score', 'KPSS Score (ref., not in consensus)',
                         'PP Score', 'ERS Score', 'Consensus Score']
    else:
        tests = ['adf', 'ers', 'pp', 'overall']
        panel_titles = ['ADF Score', 'ERS Score', 'PP Score', 'Consensus Score']

    N_nodes = len(node_names)
    N_windows = len(window_labels)

    matrices = {}
    for test in tests:
        mat = np.full((N_nodes, N_windows), np.nan)
        for j, wlabel in enumerate(window_labels):
            all_res = stationarity_per_window.get(wlabel, {})
            for i, node in enumerate(node_names):
                res = all_res.get(node, {})
                if 'error' not in res:
                    if test == 'overall':
                        val = res.get('overall', {}).get('stationarity_score')
                    else:
                        val = res.get(test, {}).get('score')
                    if val is not None:
                        mat[i, j] = val
        matrices[test] = mat

    cmap = plt.cm.RdYlGn
    cmap.set_bad('lightgray')

    n_panels = len(tests)
    fig, axes = plt.subplots(1, n_panels, figsize=(
        n_panels * max(N_windows, 3) + 2, max(N_nodes * 0.3 + 1, 4)))
    if n_panels == 1:
        axes = [axes]

    annotate = N_nodes * N_windows <= 400
    fontsize_tick = max(5, min(8, 120 // max(N_nodes, 1)))
    fontsize_label = max(5, min(7, 100 // max(N_windows, 1)))

    for ax, test, ptitle in zip(axes, tests, panel_titles):
        with np.errstate(invalid='ignore'):
            mat = np.ma.masked_invalid(matrices[test])
        im = ax.imshow(mat, vmin=0, vmax=1, cmap=cmap, aspect='auto')
        ax.set_title(ptitle, fontsize=10)
        ax.set_xticks(range(N_windows))
        ax.set_xticklabels(window_labels, rotation=45, ha='right',
                          fontsize=fontsize_label)
        ax.set_yticks(range(N_nodes))
        ax.set_yticklabels(node_names, fontsize=fontsize_tick)
        if annotate:
            for i in range(N_nodes):
                for j in range(N_windows):
                    v = matrices[test][i, j]
                    if not np.isnan(v):
                        ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                                fontsize=fontsize_tick)
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=7)

    if title:
        fig.suptitle(title, fontsize=12, y=1.01)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def save_stationarity_csv(stationarity_per_window, window_labels, save_path):
    """Concatenate summary tables across all windows and write a single CSV file.

    Parameters
    ----------
    stationarity_per_window : dict
        {window_label: all_results}.
    window_labels : list of str
        Order of windows.
    save_path : str
        Output CSV path.

    Returns
    -------
    pd.DataFrame
        Combined DataFrame.
    """
    dfs = []
    for wlabel in window_labels:
        all_res = stationarity_per_window.get(wlabel, {})
        df = create_stationarity_summary_table(all_res, window_name=wlabel)
        dfs.append(df)
    combined = pd.concat(dfs, ignore_index=True)
    combined.to_csv(save_path, index=False)
    print(f"Saved CSV: {save_path}")
    return combined
