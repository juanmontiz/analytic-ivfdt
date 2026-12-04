#!/usr/bin/env python3
"""
1_ts_processing.py — Step 1: Time Series Loading, Preprocessing, and Plotting

This module provides two preprocessing paths — a causal one and a non-causal
("offline") one, kept side by side so the choice is explicit at every call
site. See README for when to use which.

Pipeline step 1: align raw time series to a common time window, apply
optional preprocessing (demean, detrend, bandpass filter), inspect raw vs
processed visually, and persist the result.

Two preprocessing paths are provided:
  preprocess         — zero-phase (sosfiltfilt), NON-CAUSAL. Uses future
                        samples to filter past ones. Descriptive/in-sample
                        use only — do not feed this into anything claiming
                        predictive or real-time validity.
  preprocess_causal  — one-way (sosfilt), CAUSAL. Only past/current samples
                        influence each output sample. Introduces frequency-
                        dependent phase lag (see group_delay_causal). This is
                        the one to use for real-time / predictive pipelines.

Functions
---------
align_nodes           — align dict of series to largest common time window
preprocess            — demean / detrend / bandpass filter a (T, N) array (non-causal, zero-phase)
preprocess_causal     — demean / detrend / bandpass filter a (T, N) array (causal, one-way)
group_delay_causal    — report the frequency-dependent lag introduced by preprocess_causal's filter
plot_raw_vs_processed — two-column figure: raw (left) vs processed (right)
plot_time_series      — single-column figure for all series in a DataFrame
save_processed        — persist (X, labels, dates) to a .npz file
load_processed        — reload .npz → (X, labels, DatetimeIndex)
export_csv            — convert .npz to a human-readable CSV
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal as scipy_signal
import warnings
import os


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
# 1B. Preprocessing
# =============================================================================

def preprocess(X, demean=True, detrend=False, bandpass=None, dt=1.0, filter_order=4):
    """
    Apply preprocessing transforms to a (T, N) array.

    Transforms are applied in this order:
      1. Linear detrend (optional)
      2. Demean (optional, applied *after* detrend so the mean is removed
         from the detrended signal)
      3. Bandpass / lowpass / highpass Butterworth filter (optional)

    Parameters
    ----------
    X        : (T, N) ndarray — raw time series
    demean   : bool           — subtract column means (default True)
    detrend  : bool           — remove linear trend per column (default False)
    bandpass    : tuple or None  — (low_freq, high_freq) in cycles per unit of dt.
                  Examples (monthly data, dt=1):
                    (1/120, 1/12)  → 1–10 year bandpass
                    (None, 1/12)   → lowpass at 1 year
                    (1/120, None)  → highpass at 10 years
                  Uses a zero-phase Butterworth filter (sosfiltfilt).
    dt          : float — sampling interval (used for Nyquist normalisation)
    filter_order: int — Butterworth filter order (default 4). Reduce to 2 for
                  shorter series where filter settling time ≈ order/cutoff exceeds
                  data length.

    Returns
    -------
    X_proc : (T, N) float64 ndarray — preprocessed copy (X is not modified)
    """
    X_proc = X.copy().astype(float)

    if detrend:
        X_proc = scipy_signal.detrend(X_proc, axis=0, type='linear')

    if demean:
        X_proc -= X_proc.mean(axis=0)

    if bandpass is not None:
        fs  = 1.0 / dt
        nyq = 0.5 * fs
        low, high = bandpass

        if low is not None and high is not None:
            btype = 'bandpass'
            Wn    = [low / nyq, high / nyq]
        elif low is None and high is not None:
            btype = 'lowpass'
            Wn    = high / nyq
        elif low is not None and high is None:
            btype = 'highpass'
            Wn    = low / nyq
        else:
            warnings.warn("preprocess: bandpass=(None, None) — filter skipped.")
            Wn = None

        if Wn is not None:
            sos = scipy_signal.butter(filter_order, Wn, btype=btype, output='sos')
            # padlen: 3 full periods of the lowest cutoff frequency, for a
            # comfortable transient-decay margin (1 period is the bare
            # minimum and leaves little safety margin).
            pad = int(round(3.0 / (low if low is not None else high) / dt))
            T   = X_proc.shape[0]
            # sosfiltfilt requires T > pad; cap and warn if signal is short.
            if pad >= T:
                pad_capped = T - 1
                warnings.warn(
                    f"preprocess: padlen={pad} >= signal length T={T}; "
                    f"capping at {pad_capped}. Filter edge quality will be "
                    f"degraded — interpret results near window boundaries "
                    f"with caution."
                )
                pad = pad_capped
            for i in range(X_proc.shape[1]):
                X_proc[:, i] = scipy_signal.sosfiltfilt(sos, X_proc[:, i], padlen=pad)

    return X_proc


def preprocess_causal(X, demean=True, detrend=False, bandpass=None, dt=1.0,
                       filter_order=4, burn_in_periods=3):
    """
    CAUSAL counterpart of preprocess(): demean / detrend / bandpass a (T, N)
    array using a one-way filter (scipy.signal.sosfilt), so that output
    sample i depends only on input samples <= i. Use this instead of
    preprocess() whenever the result feeds a predictive or real-time
    pipeline — preprocess() is zero-phase and therefore uses future samples
    to compute past output values, which silently leaks look-ahead
    information into anything fit or evaluated causally downstream.

    Trade-off vs. preprocess(): this filter introduces frequency-dependent
    phase lag (a real, causal filter cannot have zero phase — see
    group_delay_causal below to quantify it for your passband) and requires
    a burn-in period at the start of any run before its output should be
    trusted (there is no reflected-padding trick available for a one-way
    filter — the transient can only be resolved by feeding it real
    historical samples).

    Parameters
    ----------
    X                : (T, N) ndarray — raw time series
    demean           : bool — subtract column means (default True)
    detrend          : bool — remove linear trend per column (default False)
    bandpass         : tuple or None — same convention as preprocess():
                       (low_freq, high_freq) in cycles per unit of dt.
    dt               : float — sampling interval
    filter_order     : int — Butterworth filter order (default 4). Unlike
                       preprocess() (which applies the filter twice, forward
                       + backward, for an effective ~2x order), this applies
                       it once — so filter_order here is the true, effective
                       order of the response.
    burn_in_periods  : int — how many periods of the lowest cutoff frequency
                       to treat as unreliable "warm-up" at the start of the
                       output (default 3, matching preprocess()'s padlen
                       margin). This is advisory only: preprocess_causal does
                       NOT trim the array, it only computes and returns
                       burn_in_samples so callers can decide (e.g. exclude
                       those samples from any real-time decision, but still
                       keep them so the filter has state to build on).

    Returns
    -------
    X_proc          : (T, N) float64 ndarray — causally filtered copy
    burn_in_samples : int — number of leading samples to treat as unreliable
                      warm-up (0 if bandpass is None)
    """
    X_proc = X.copy().astype(float)
    burn_in_samples = 0

    if detrend:
        # NOTE: scipy.signal.detrend's default least-squares fit uses the
        # whole segment, which is itself non-causal. For a genuinely causal
        # pipeline, detrend upstream with a causal method (e.g. a rolling
        # regression) or leave detrend=False and rely on the bandpass low
        # cutoff to remove drift instead.
        X_proc = scipy_signal.detrend(X_proc, axis=0, type='linear')

    if demean:
        X_proc -= X_proc.mean(axis=0)

    if bandpass is not None:
        fs  = 1.0 / dt
        nyq = 0.5 * fs
        low, high = bandpass

        if low is not None and high is not None:
            btype = 'bandpass'
            Wn    = [low / nyq, high / nyq]
        elif low is None and high is not None:
            btype = 'lowpass'
            Wn    = high / nyq
        elif low is not None and high is None:
            btype = 'highpass'
            Wn    = low / nyq
        else:
            warnings.warn("preprocess_causal: bandpass=(None, None) — filter skipped.")
            Wn = None

        if Wn is not None:
            sos = scipy_signal.butter(filter_order, Wn, btype=btype, output='sos')
            burn_in_samples = int(round(
                burn_in_periods / (low if low is not None else high) / dt))
            T = X_proc.shape[0]
            if burn_in_samples >= T:
                warnings.warn(
                    f"preprocess_causal: burn_in_samples={burn_in_samples} >= "
                    f"signal length T={T}; the entire output should be "
                    f"treated as unreliable warm-up."
                )
            for i in range(X_proc.shape[1]):
                X_proc[:, i] = scipy_signal.sosfilt(sos, X_proc[:, i])

    return X_proc, burn_in_samples


def fit_validation_preprocessor(train, demean=True, detrend=False, bandpass=None,
                                dt=1.0, filter_order=4):
    """Fit causal validation preprocessing on ``train`` and transform it.

    All fitted quantities are derived from the training segment only.  The
    returned state can be passed to :func:`transform_validation_test` so the
    test segment uses the training trend, centering, and final filter state.
    """
    train = np.asarray(train, dtype=float)
    if train.ndim != 2:
        raise ValueError("fit_validation_preprocessor: train must have shape (T, N).")
    if train.shape[0] == 0:
        raise ValueError("fit_validation_preprocessor: train must contain at least one sample.")
    if not np.isfinite(train).all():
        raise ValueError("fit_validation_preprocessor: train must contain only finite values.")

    n_train, node_count = train.shape
    train_proc = train.copy()
    intercept = slope = None

    if detrend:
        time = np.arange(n_train, dtype=float)
        coefficients, _, _, _ = np.linalg.lstsq(
            np.column_stack((np.ones(n_train), time)), train_proc, rcond=None
        )
        intercept, slope = coefficients
        train_proc -= intercept + time[:, None] * slope

    train_mean = train_proc.mean(axis=0)
    if demean:
        train_proc -= train_mean

    sos = zf = None
    burn_in_samples = 0
    burn_in_periods = 3
    if bandpass is not None:
        fs = 1.0 / dt
        nyq = 0.5 * fs
        low, high = bandpass

        if low is not None and high is not None:
            btype = 'bandpass'
            Wn = [low / nyq, high / nyq]
        elif low is None and high is not None:
            btype = 'lowpass'
            Wn = high / nyq
        elif low is not None and high is None:
            btype = 'highpass'
            Wn = low / nyq
        else:
            warnings.warn(
                "fit_validation_preprocessor: bandpass=(None, None) — filter skipped."
            )
            Wn = None

        if Wn is not None:
            sos = scipy_signal.butter(filter_order, Wn, btype=btype, output='sos')
            burn_in_samples = int(round(
                burn_in_periods / (low if low is not None else high) / dt))
            zi = np.zeros((sos.shape[0], 2, node_count))
            train_proc, zf = scipy_signal.sosfilt(sos, train_proc, axis=0, zi=zi)

    state = {
        'protocol': 'causal_train_fitted_v1',
        'train_mean': train_mean,
        'intercept': intercept,
        'slope': slope,
        'sos': sos,
        'zf': zf,
        'config': {
            'demean': demean,
            'detrend': detrend,
            'bandpass': bandpass,
            'dt': dt,
            'filter_order': filter_order,
        },
        'node_count': node_count,
        'n_train': n_train,
        'burn_in': {
            'periods': burn_in_periods,
            'samples': burn_in_samples,
        },
    }
    return train_proc, state


def transform_validation_test(test, state):
    """Transform ``test`` using only quantities fitted by the training segment."""
    test = np.asarray(test, dtype=float)
    if test.ndim != 2:
        raise ValueError("transform_validation_test: test must have shape (T, N).")
    if test.shape[1] != state['node_count']:
        raise ValueError("transform_validation_test: test node count does not match state.")
    if not np.isfinite(test).all():
        raise ValueError("transform_validation_test: test must contain only finite values.")
    if test.shape[0] == 0:
        return test.copy()

    test_proc = test.copy()
    config = state['config']
    if config['detrend']:
        time = np.arange(state['n_train'], state['n_train'] + len(test_proc), dtype=float)
        test_proc -= state['intercept'] + time[:, None] * state['slope']
    if config['demean']:
        test_proc -= state['train_mean']
    if state['sos'] is not None:
        test_proc, _ = scipy_signal.sosfilt(
            state['sos'], test_proc, axis=0, zi=state['zf']
        )
    return test_proc


def group_delay_causal(bandpass, dt=1.0, filter_order=4, n_freqs=512):
    """
    Report the phase (group) delay of the causal filter used by
    preprocess_causal, across the passband. A causal IIR filter has
    frequency-dependent, generally nonlinear phase — there is no single
    "the lag is N samples" answer the way there is for a symmetric FIR
    filter. Call this before trusting preprocess_causal's output as a
    live/real-time signal, so you know how stale the "current" filtered
    value actually is.

    Parameters
    ----------
    bandpass     : tuple — same (low, high) convention as preprocess_causal
    dt           : float — sampling interval
    filter_order : int — must match the order passed to preprocess_causal
    n_freqs      : int — number of frequency points to evaluate

    Returns
    -------
    dict with:
      freqs        : (n_freqs,) ndarray — frequencies (cycles per unit dt)
                     within the passband
      delay_samples: (n_freqs,) ndarray — group delay in samples at each freq
      delay_units  : (n_freqs,) ndarray — group delay in units of dt (e.g. days)
      summary      : str — min/median/max delay across the passband, for a
                     quick sanity check
    """
    fs  = 1.0 / dt
    nyq = 0.5 * fs
    low, high = bandpass

    if low is not None and high is not None:
        btype = 'bandpass'
        Wn    = [low / nyq, high / nyq]
        f_lo, f_hi = low, high
    elif low is None and high is not None:
        btype = 'lowpass'
        Wn    = high / nyq
        f_lo, f_hi = high / 20.0, high
    elif low is not None and high is None:
        btype = 'highpass'
        Wn    = low / nyq
        f_lo, f_hi = low, low * 20.0
    else:
        raise ValueError("group_delay_causal: bandpass=(None, None) has no filter to analyse.")

    sos = scipy_signal.butter(filter_order, Wn, btype=btype, output='sos')
    w   = np.linspace(2 * np.pi * f_lo / fs, 2 * np.pi * f_hi / fs, n_freqs)
    w_out, gd_samples = scipy_signal.group_delay(
        scipy_signal.sos2tf(sos), w=w, fs=2 * np.pi)
    freqs         = w_out * fs / (2 * np.pi)
    delay_samples = gd_samples
    delay_units   = gd_samples * dt

    summary = (f"group delay across passband [{f_lo:.5g}, {f_hi:.5g}] "
               f"cycles/dt: min={delay_units.min():.1f}, "
               f"median={np.median(delay_units):.1f}, "
               f"max={delay_units.max():.1f} (units of dt)")

    return {
        'freqs': freqs,
        'delay_samples': delay_samples,
        'delay_units': delay_units,
        'summary': summary,
    }


# =============================================================================
# 1C. Visualisation
# =============================================================================

def plot_raw_vs_processed(X_raw, X_proc, labels, dt_index=None, h_size=8, v_size=1.5, labelrotation=30, save_path=None, dpi=200):
    """
    Two-column figure: raw series (left) and processed series (right).

    Parameters
    ----------
    X_raw    : (T, N) ndarray
    X_proc   : (T, N) ndarray
    labels   : list of str — node names
    dt_index : array-like of dates or None (integer index if None)
    h_size   : float — horizontal size of the figure
    v_size   : float — vertical size of each subplot
    save_path: str or None
    dpi      : int — dots per inch for PNG (default 200)
    """
    N = X_raw.shape[1]
    t = dt_index if dt_index is not None else np.arange(X_raw.shape[0])

    fig, axes = plt.subplots(N, 2, figsize=(h_size, v_size * N), sharex='col')
    if N == 1:
        axes = axes[np.newaxis, :]

    for i, label in enumerate(labels):
         ax_raw  = axes[i, 0]
         ax_proc = axes[i, 1]

         ax_raw.plot(t, X_raw[:, i], linewidth=0.5, alpha=0.85, color='steelblue')
         ax_raw.axhline(0, color='gray', linewidth=0.4, alpha=0.5)
         ax_raw.set_ylabel(label, fontsize=plt.rcParams['font.size'])
         ax_raw.grid(True, alpha=0.25)

         ax_proc.plot(t, X_proc[:, i], linewidth=0.5, alpha=0.85, color='firebrick')
         ax_proc.axhline(0, color='gray', linewidth=0.4, alpha=0.5)
         ax_proc.grid(True, alpha=0.25)

    axes[0, 0].set_title('Raw', fontsize=plt.rcParams['axes.titlesize'])
    axes[0, 1].set_title('Processed', fontsize=plt.rcParams['axes.titlesize'])
    axes[-1, 0].set_xlabel('Date')
    axes[-1, 0].tick_params(axis='x', labelrotation=labelrotation)
    plt.setp(axes[-1, 0].get_xticklabels(), ha='right')
    axes[-1, 1].set_xlabel('Date')
    axes[-1, 1].tick_params(axis='x', labelrotation=labelrotation)
    plt.setp(axes[-1, 1].get_xticklabels(), ha='right')

    plt.suptitle('Time Series: Raw vs Processed', fontsize=plt.rcParams['axes.titlesize'], y=1.01)
    plt.tight_layout()
    if save_path:
        # Remove extension if present, then save as PNG+SVG
        base_path = save_path.rsplit('.', 1)[0] if '.' in save_path else save_path
        _save_figure_png_svg(base_path, dpi=dpi)
    plt.show()


def plot_time_series(df, h_size=8, v_size=1.5, save_path=None, dpi=200):
    """
    Plot all series in a DataFrame (one subplot per column, shared x-axis).

    Parameters
    ----------
    df        : pd.DataFrame with DatetimeIndex
    h_size   : float — horizontal size of the figure
    v_size   : float — vertical size of each subplot
    save_path : str or None
    """
    fig, axes = plt.subplots(len(df.columns), 1,
                             figsize=(h_size, v_size * len(df.columns)), sharex=True)
    if len(df.columns) == 1:
        axes = [axes]
    for ax, col in zip(axes, df.columns):
        ax.plot(df.index, df[col], linewidth=0.5, alpha=0.8)
        ax.set_ylabel(col, fontsize=plt.rcParams['axes.labelsize'])
        ax.axhline(0, color='gray', linewidth=0.5, alpha=0.5)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel('Date')
    axes[0].set_title('Time Series')
    plt.tight_layout()
    if save_path:
        # Remove extension if present, then save as PNG+SVG
        base_path = save_path.rsplit('.', 1)[0] if '.' in save_path else save_path
        _save_figure_png_svg(base_path, dpi=dpi)
    plt.show()


# =============================================================================
# 1D. Persistence
# =============================================================================

def save_processed(X, labels, dt_index, path):
    """
    Save processed time series to a compressed .npz file.

    Stored arrays
    -------------
    X      : (T, N) float64
    labels : (N,)   str
    dates  : (T,)   str   ISO format YYYY-MM-DD

    Parameters
    ----------
    X        : (T, N) ndarray
    labels   : list of str
    dt_index : pd.DatetimeIndex or array-like of dates
    path     : str — output path (add .npz extension if omitted)
    """
    dates = np.array([str(d)[:10] for d in dt_index])
    np.savez_compressed(
        path,
        X      = X.astype(np.float64),
        labels = np.array(labels, dtype=str),
        dates  = dates,
    )
    print(f"  save_processed → {path}  (shape {X.shape[0]}×{X.shape[1]})")


def load_processed(path):
    """
    Load a .npz file saved by save_processed().

    Returns
    -------
    X        : (T, N) float64 ndarray
    labels   : list of str
    dt_index : pd.DatetimeIndex
    """
    data     = np.load(path, allow_pickle=True)
    X        = data['X']
    labels   = list(data['labels'])
    dt_index = pd.to_datetime(data['dates'])
    print(f"  load_processed ← {path}  (shape {X.shape[0]}×{X.shape[1]})")
    return X, labels, dt_index


def export_csv(path_npz, path_csv=None):
    """
    Load a .npz saved by save_processed() and export to a human-readable CSV.

    Parameters
    ----------
    path_npz : str — input .npz file
    path_csv : str or None — output path (defaults to same stem + .csv)

    Returns
    -------
    df : pd.DataFrame — the exported table (index = date, columns = labels)
    """
    X, labels, dt_index = load_processed(path_npz)
    df = pd.DataFrame(X, index=dt_index, columns=labels)
    df.index.name = 'date'

    if path_csv is None:
        path_csv = os.path.splitext(path_npz)[0] + '.csv'

    df.to_csv(path_csv)
    print(f"  export_csv → {path_csv}")
    return df


# =============================================================================
# UNUSED — Not wired to any notebook or pipeline
# =============================================================================

# =============================================================================
# 1A. Alignment
# =============================================================================

def align_nodes(data_dict, node_names=None):
    """
    Align multiple time series to the largest common time window.

    Parameters
    ----------
    data_dict  : dict {name: pd.Series or pd.DataFrame} with DatetimeIndex
    node_names : list of str — subset of keys to use (default: all keys)

    Returns
    -------
    X          : (T, N) float64 ndarray — aligned raw values
    labels     : list of str            — node names (column order)
    dt_index   : pd.DatetimeIndex       — common time axis (rows of X)
    """
    if node_names is None:
        node_names = list(data_dict.keys())

    series_list = []
    for name in node_names:
        s = data_dict[name]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        series_list.append(s.rename(name))

    df = pd.concat(series_list, axis=1).dropna()
    if len(df) == 0:
        raise ValueError("align_nodes: no overlapping time points found across all nodes.")

    T, N = df.shape
    print(f"  align_nodes: {T} time points × {N} nodes  "
          f"({df.index[0].date()} – {df.index[-1].date()})")
    return df.values.astype(float), list(df.columns), df.index
