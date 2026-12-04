# Step 1 — Time Series Processing

**File:** `1_ts_processing.py`

> This module offers **two preprocessing paths**: `preprocess()` (zero-phase,
> non-causal) and `preprocess_causal()` (one-way, causal). Use the causal path
> when the filtered series (or anything fit on it) needs to be valid for
> **real-time / predictive** use — output at time `t` must never depend on
> data from `t' > t`. Use the offline path for purely **descriptive /
> in-sample** analysis of a full historical series, where its cleaner passband
> (no phase distortion) is worth the non-causality. See §3 below.

This is pipeline step 1. It loads raw time series, aligns them to a common time window, applies preprocessing transforms (demean, detrend, bandpass filter), and persists the result for downstream analysis.

---

## Table of contents

1. [Overview of functions](#1-overview-of-functions)
2. [Alignment — `align_nodes`](#2-alignment--align_nodes)
3. [Two preprocessing paths: causal vs. offline](#3-two-preprocessing-paths-causal-vs-offline)
4. [Offline preprocessing — `preprocess`](#4-offline-preprocessing--preprocess)
   - 4.1 [Transform order](#41-transform-order)
   - 4.2 [Bandpass filter design](#42-bandpass-filter-design)
   - 4.3 [Filter settings for this project](#43-filter-settings-for-this-project)
   - 4.4 [Edge effects and padding](#44-edge-effects-and-padding)
   - 4.5 [Why SOS form instead of b,a](#45-why-sos-form-instead-of-ba)
5. [Causal preprocessing — `preprocess_causal`](#5-causal-preprocessing--preprocess_causal)
   - 5.1 [Why a separate function, not a flag](#51-why-a-separate-function-not-a-flag)
   - 5.2 [Burn-in instead of edge padding](#52-burn-in-instead-of-edge-padding)
   - 5.3 [Phase lag — `group_delay_causal`](#53-phase-lag--group_delay_causal)
   - 5.4 [Detrend caveat](#54-detrend-caveat)
6. [Visualisation](#6-visualisation)
7. [Persistence](#7-persistence)
8. [Typical usage](#8-typical-usage)

---

## 1. Overview of functions

| Function | Purpose |
|---|---|
| `align_nodes(data_dict, node_names)` | Align a dict of series to the largest common time window |
| `preprocess(X, ...)` | Demean / detrend / bandpass a `(T, N)` array — **non-causal**, zero-phase |
| `preprocess_causal(X, ...)` | Demean / detrend / bandpass a `(T, N)` array — **causal**, one-way |
| `group_delay_causal(bandpass, ...)` | Report the frequency-dependent lag introduced by `preprocess_causal`'s filter |
| `plot_raw_vs_processed(...)` | Two-column figure: raw (left) vs processed (right) |
| `plot_time_series(df, ...)` | Single-column figure for all series in a DataFrame |
| `save_processed(X, labels, dates, path)` | Persist `(X, labels, dates)` to a compressed `.npz` file |
| `load_processed(path)` | Reload `.npz` → `(X, labels, DatetimeIndex)` |
| `export_csv(path_npz, path_csv)` | Convert `.npz` to a human-readable CSV |

---

## 2. Alignment — `align_nodes`

```python
X, labels, dt_index = align_nodes(data_dict, node_names=None)
```

Takes a dictionary of `{name: pd.Series}` objects (each with a `DatetimeIndex`) and aligns them to their **largest common time window** by inner-joining on the date index and dropping any rows with missing values.

**Returns:**

| Variable | Shape | Description |
|---|---|---|
| `X` | `(T, N)` float64 | Aligned raw values |
| `labels` | `[str, ...]` | Node names (column order matches `X`) |
| `dt_index` | `pd.DatetimeIndex` | Common time axis |

---

## 3. Two preprocessing paths: causal vs. offline

| | `preprocess` | `preprocess_causal` |
|---|---|---|
| Filter application | `scipy.signal.sosfiltfilt` (forward + backward) | `scipy.signal.sosfilt` (forward only) |
| Uses future samples? | **Yes** — each output sample depends on the whole series, past and future | **No** — output sample `i` depends only on input samples `<= i` |
| Phase | Zero (no distortion) | Frequency-dependent lag (see §5.3) |
| Effective filter order | ~2× `filter_order` (filtered twice) | `filter_order` (filtered once) |
| Edge handling | Reflected padding at both ends (§4.4) | Burn-in period at the start only (§5.2) — there is no equivalent trick for the causal case, since a one-way filter has no "future" to reflect from at the end |
| Use for | Descriptive/in-sample fitting where the full history is available up front | Predictive / real-time pipelines, or any backtest where a decision at time `t` may only use data up to `t` |

**Rule of thumb:** if the question is "what were the dynamics over this historical window", use `preprocess`. If the question is "what does the filtered signal say *right now*, using only what's known so far", use `preprocess_causal`.

---

## 4. Offline preprocessing — `preprocess`

```python
X_proc = preprocess(X, demean=True, detrend=False, bandpass=None, dt=1.0)
```

Applies optional transforms to a `(T, N)` array. The original array is never modified (a copy is made internally). **Non-causal** — see §3 before using this for anything predictive.

### 4.1 Transform order

Transforms are applied in a fixed order to avoid interactions:

1. **Linear detrend** (`detrend=True`) — removes the least-squares linear trend from each column independently using `scipy.signal.detrend`.
2. **Demean** (`demean=True`) — subtracts the column mean. Applied *after* detrend so the mean is removed from the detrended signal, not the raw one.
3. **Bandpass filter** (`bandpass=(low, high)`) — zero-phase Butterworth filter. Applied last so it operates on an already-centered signal.

### 4.2 Bandpass filter design

The filter is a **4th-order Butterworth** designed via `scipy.signal.butter` and applied zero-phase via `scipy.signal.sosfiltfilt`. Three modes are supported depending on which cutoffs are provided:

| `bandpass` argument | Filter type | Retains |
|---|---|---|
| `(low, high)` | Bandpass | `low < f < high` |
| `(None, high)` | Lowpass | `f < high` |
| `(low, None)` | Highpass | `f > low` |
| `(None, None)` | *(skipped)* | — |

Frequencies are in **cycles per unit of `dt`**. With daily data and `dt=1.0` (the default), frequencies are in cycles per trading day.

### 4.3 Filter settings for this project

The global bandpass applied to all market series is:

```python
GLOBAL_BANDPASS = (1/252, 1/5)
```

| Parameter | Value | Period |
|---|---|---|
| Low cutoff | `1/252` | ~252 trading days ≈ 1 year |
| High cutoff | `1/5` | 5 trading days ≈ 1 week |

**Rationale:**

- **Low cutoff `1/252`** — removes secular trends and unit-root-like drift with periods longer than one year. These low-frequency components would dominate the signal and bias mean-reversion parameter estimates in the OU/FDT framework.
- **High cutoff `1/5`** — removes microstructure noise and short-term effects with periods shorter than one week. Oscillations at this scale do not reflect the mean-reverting dynamics of interest and would inflate the variance of OU parameter estimates.
- **Resulting passband** — retains dynamics on timescales from **1 week to 1 year**, the relevant range for intermediate-scale market fluctuations in an FDT framework.

**Global filtering strategy:**

The filter is applied **once to the full series** (~45 years, ~11,340 trading days), and overlapping windows are then extracted from the filtered signal. This is preferred over per-window filtering because:

- The full series provides ~45 cycles of the annual component, making the low-frequency edge `1/252` extremely well-conditioned.
- Edge effects are confined to the start and end of the full series, not repeated at every window boundary.
- Window length is decoupled from filter conditioning requirements. With per-window filtering, the low cutoff period cannot exceed W/3 to W/5 of the window length — a constraint that does not apply here.

### 4.4 Edge effects and padding

**The problem.** Any IIR filter produces a transient artifact near the boundaries of the series. At sample 0, the filter has no "past" to look at and initialises from a zero state, causing an exponentially-decaying startup error that can persist for many samples. For a low cutoff at `1/252` cycles/day, this transient can extend for ~252 samples — an entire year of data.

**How `sosfiltfilt` handles this.** `sosfiltfilt` applies the filter **forward and backward**, which eliminates phase distortion (zero-phase output). Before filtering, it pads both ends of the series by reflecting the signal around each endpoint ("odd" reflection: the reflected copy is sign-flipped so the junction is continuous with zero slope). This allows the filter to "see" realistic signal values at the boundary instead of zeros, dramatically reducing the startup transient.

The reflection looks like this:

```
Original:    [a b c d e f g h i j]

With padlen=P (reflected/odd):
Extended: [...d c b | a b c d e f g h i j | i h g...] (P samples on each side)
              <pad>   <------original------>  <pad>

Filter the extended version → crop back to original length
```

**Why the default `padlen` is insufficient.** The default value used internally by scipy is approximately `3 * filter_order`, which for a 4th-order bandpass gives ~26 samples. This is completely inadequate for a low cutoff at `1/252` cycles/day, where the filter's impulse response decays over hundreds of samples.

**The fix implemented here.** `padlen` is set to **three** full periods of the lowest cutoff frequency (bumped up from one period — one period is the bare minimum and leaves little safety margin; the series is long enough (~11,340 samples) that the extra cost is negligible):

```python
pad = int(round(3.0 / (low if low is not None else high) / dt))
```

For `low = 1/252` and `dt = 1.0` this gives `pad = 756` samples (~3 trading years). This ensures the reflected padding is long enough for the filter's transient to fully decay before it reaches the original data.

**Residual edge exclusion.** Even with padding, a small residual artifact may remain at the very start and end of the filtered series. As a practical precaution, avoid extracting analysis windows from the first and last ~756 days of the filtered output.

### 4.5 Why SOS form instead of b,a

The filter is designed with `output='sos'` (second-order sections) rather than the traditional `(b, a)` transfer function form. For higher-order filters, the `(b, a)` representation accumulates floating-point rounding errors that can cause numerical instability (ringing, divergence). The SOS form factors the filter into a cascade of biquad stages, each of which is numerically well-conditioned. Both `sosfiltfilt` and `sosfilt` operate directly on the SOS cascade without converting back to `(b, a)`.

---

## 5. Causal preprocessing — `preprocess_causal`

```python
X_proc, burn_in_samples = preprocess_causal(X, demean=True, detrend=False,
                                            bandpass=None, dt=1.0,
                                            filter_order=4, burn_in_periods=3)
```

Same transform order and same bandpass argument convention as `preprocess` (§4.1–4.2), but the filter is applied with `scipy.signal.sosfilt` — a single forward pass. Output sample `i` depends only on input samples `<= i`: no future data leaks into the past.

### 5.1 Why a separate function, not a flag

Causal and offline filtering aren't interchangeable at the call site — the whole point is that code consuming `preprocess`'s output must never be mistaken for something that could run in real time, and vice versa. A boolean flag on one function makes that mistake one accidental default away; two functions with different names make the choice explicit everywhere they're called (including in a `grep`).

### 5.2 Burn-in instead of edge padding

A one-way filter has no future samples to reflect at the start of the series (that's the whole point — see §4.4 for what `preprocess` does instead). So instead of padding, `preprocess_causal` reports how many leading samples should be treated as unreliable "warm-up":

```python
burn_in_samples = int(round(burn_in_periods / (low if low is not None else high) / dt))
```

With the project's `GLOBAL_BANDPASS = (1/252, 1/5)` and the default `burn_in_periods=3`, this is `756` samples (~3 trading years) — matching the padding margin used in `preprocess` (§4.4), for consistency between the two paths.

**Important:** `preprocess_causal` does **not** trim the array — it returns the full-length output plus `burn_in_samples` so the caller decides. Do not truncate the input before filtering: the filter still needs those early samples as history to build its internal state, even if the *output* over that span is discarded. In a live/streaming setting, this means: keep the filter running continuously from as far back as possible, and only start trusting/using its output once you're `burn_in_samples` past the point that state started accumulating — not `burn_in_samples` into every batch you happen to process.

### 5.3 Phase lag — `group_delay_causal`

```python
gd = group_delay_causal(bandpass, dt=1.0, filter_order=4)
print(gd['summary'])
```

A causal filter cannot have zero phase — trading away that property for causality is the whole trade-off. For a Butterworth filter the phase is nonlinear, so there is no single "the signal lags by N samples" answer; the lag depends on frequency. `group_delay_causal` evaluates the group delay across the passband and returns per-frequency values plus a one-line summary.

For this project's `GLOBAL_BANDPASS = (1/252, 1/5)`, order 4: the delay ranges from roughly **2–3 days near the high-cutoff (weekly) end up to ~150 days near the low-cutoff (annual) end**. In other words, whatever the "current" causally-filtered value says about the slow, annual-scale component of the signal is describing something closer to 5 months ago than to today. **Check this before treating `preprocess_causal`'s output as a live nowcast** — if that lag is too large for the intended use, consider a lower filter order (less steep rolloff, but less delay) or a causal FIR design with a shorter, more predictable delay.

### 5.4 Detrend caveat

`scipy.signal.detrend`'s default least-squares fit uses the *entire* segment passed to it — which is itself non-causal (the trend line for sample 0 depends on sample T-1). `preprocess_causal` still exposes `detrend=True` for parity with `preprocess`, but using it defeats the causal guarantee. For a genuinely causal pipeline, either leave `detrend=False` (the bandpass low cutoff already removes drift on timescales longer than ~1 year) or replace it with a causal detrending method (e.g. a rolling/expanding-window regression) upstream.

---

## 6. Visualisation

### `plot_raw_vs_processed`

```python
plot_raw_vs_processed(X_raw, X_proc, labels, dt_index=None, h_size=8, v_size=1.5, save_path=None)
```

Produces a two-column figure with one row per node. The left column shows the raw series (blue), the right column shows the processed series (red). A horizontal zero line is drawn on each panel. Works with the output of either `preprocess` or `preprocess_causal`.

### `plot_time_series`

```python
plot_time_series(df, h_size=8, v_size=1.5, save_path=None)
```

Plots all columns of a DataFrame in stacked subplots sharing a common x-axis. Useful for a quick visual inspection of any DataFrame with a DatetimeIndex.

---

## 7. Persistence

Processed data is stored as a **compressed NumPy archive** (`.npz`) containing three arrays:

| Array | dtype | Description |
|---|---|---|
| `X` | float64 `(T, N)` | Preprocessed time series |
| `labels` | str `(N,)` | Node names |
| `dates` | str `(T,)` | ISO dates `YYYY-MM-DD` |

`save_processed` does not record which preprocessing path (causal vs. offline) was used to produce `X` — keep that straight via file naming or a separate manifest, since both paths return equal-shaped arrays that look identical on disk.

### `save_processed`

```python
save_processed(X, labels, dt_index, path)
```

### `load_processed`

```python
X, labels, dt_index = load_processed(path)
```

Returns `dt_index` as a `pd.DatetimeIndex`.

### `export_csv`

```python
df = export_csv(path_npz, path_csv=None)
```

Converts a `.npz` file to a CSV with `date` as the index. If `path_csv` is not specified, it defaults to the same stem as the `.npz` file with a `.csv` extension.

---

## 8. Typical usage

```python
from 1_ts_processing import (align_nodes, preprocess, preprocess_causal,
                              group_delay_causal, save_processed,
                              plot_raw_vs_processed)

GLOBAL_BANDPASS = (1/252, 1/5)  # cycles per trading day

# 1. Align raw series
X_raw, labels, dt_index = align_nodes(raw_data_dict)

# 2a. Offline/descriptive path (in-sample fitting only — see §3)
X_proc = preprocess(X_raw, demean=True, detrend=False,
                    bandpass=GLOBAL_BANDPASS, dt=1.0)

# 2b. Causal path (predictive / real-time use)
X_proc_causal, burn_in = preprocess_causal(X_raw, demean=True, detrend=False,
                                           bandpass=GLOBAL_BANDPASS, dt=1.0)
gd = group_delay_causal(GLOBAL_BANDPASS, dt=1.0)
print(gd['summary'])
print(f'Discard/flag the first {burn_in} samples as warm-up.')

# 3. Inspect visually
plot_raw_vs_processed(X_raw, X_proc_causal, labels, dt_index=dt_index,
                      save_path='figures/raw_vs_processed_causal.png')

# 4. Persist
save_processed(X_proc_causal, labels, dt_index, path='data/processed_causal.npz')

# 5. Reload downstream
X, labels, dt_index = load_processed('data/processed_causal.npz')
```

> **Note (causal path):** treat the first `burn_in_samples` (~756 days with the project's default settings) as unreliable warm-up — don't trim them from the array (the filter needs that history), but don't act on filtered values in that span either.
>
> **Note (offline path):** when extracting analysis windows from `X_proc`, avoid windows that start within the first ~756 days or end within the last ~756 days of the series, as residual filter edge artifacts may be present there.

---

## 9. Window construction is already causal

Sliding-window construction lives in the notebook layer
(`IVFDT_Markets_Standard_OU_windows_overlapping.ipynb`), not in
`3_ou_parameters_fitting.py`. It's worth recording here anyway: the window
construction there is **backward-anchored** — each window spans
`[end - WINDOW_MONTHS, end]` and is labeled/plotted at its `end` date
(`WINDOW_TIME='end'`). That means a window's parameter estimate never looks
past the window's own end date, which is already the correct behavior for
real-time use.

The leak was never in the windowing — it was entirely in what fed those
windows. The notebook's `'global'` and `'local'` preprocessing modes both
call `preprocess_causal()` (not `preprocess()`), and windows that overlap the
resulting burn-in span are flagged (not silently included) — the same
principle as the offline path's edge-artifact exclusion (§4.4), applied to
the causal path's warm-up instead.
