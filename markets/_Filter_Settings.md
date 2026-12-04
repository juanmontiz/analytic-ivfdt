# Bandpass Filter Settings

> This project provides two filter application modes — non-causal (`preprocess()`,
> zero-phase `sosfiltfilt`) and causal (`preprocess_causal()`, one-way `sosfilt`).
> Same cutoffs either way — the choice of *what* to keep (1 week – 1 year
> dynamics) doesn't depend on causality, only *how* the filter reaches that
> answer does. See `1_README_TS_Processing.md` §3–5 for the full discussion of
> which to use when.

## Configuration

```python
GLOBAL_BANDPASS = (1/252, 1/5)
```

Frequencies are in units of cycles per trading day.

| Parameter | Value | Period |
|-----------|-------|--------|
| Low cutoff | 1/252 | ~252 trading days ≈ 1 year |
| High cutoff | 1/5 | 5 trading days ≈ 1 week |

---

## Justification

### Low cutoff — `1/252` (annual)

Removes low-frequency secular trends and unit-root-like drift with periods longer than one year. This isolates the fluctuation dynamics relevant to FDT/OU analysis by stripping out components that would otherwise dominate the signal and bias mean-reversion parameter estimates.

### High cutoff — `1/5` (weekly)

Removes high-frequency microstructure noise and short-term effects with periods shorter than one week. Oscillations at this scale are unlikely to reflect the mean-reverting dynamics of interest and would inflate the variance of OU parameter estimates.

### Resulting passband

The filter retains dynamics on timescales from **1 week to 1 year**, which is the relevant range for studying intermediate-scale market fluctuations in an FDT framework.

---

## Two filter application modes: non-causal vs. causal

`preprocess()` applies the bandpass **non-causally**: zero-phase `scipy.signal.sosfiltfilt`, applied once to the full series, then overlapping windows are extracted from the filtered signal. Each output sample depends on the whole series, past and future — fine for descriptive/in-sample analysis, wrong for anything predictive.

`preprocess_causal()` applies the same bandpass **causally**: `scipy.signal.sosfilt`, a single forward pass, so output sample `i` never depends on input sample `j > i`. Use this whenever the filtered series (or anything fit on it) needs to be valid for real-time or predictive use.

Practical consequences of going causal:

- **No edge padding trick.** The non-causal filter pads both ends by reflection, using future-looking tricks that are only valid because the whole series is already known. A one-way filter has nothing to reflect at the start — instead, a **burn-in period** of leading samples is flagged (not trimmed) as unreliable warm-up. See `1_ts_processing.py:preprocess_causal`.
- **Phase lag, not phase distortion.** The non-causal filter has zero phase (no distortion, but non-causal). The causal filter has real, frequency-dependent phase lag — there is no "the delay is N samples" single number for a Butterworth design. Use `group_delay_causal()` to quantify it for the exact passband/order in use before trusting the "current" filtered value as a live signal.
- **Right-edge behavior differs fundamentally.** For the non-causal filter, the *only* concern is the two hard boundaries (start and end) of an otherwise-fixed series — the interior is safe. For the causal filter, every point in time is effectively a "right edge" — the filter's current output is always computed from what's behind it, same as it would be live. The lag characterized by `group_delay_causal` applies at every point, not just near a boundary.

### Practical note on padding / burn-in

`preprocess()` uses `padlen` set to **3** full periods of the lowest cutoff frequency (~756 days for `GLOBAL_BANDPASS = (1/252, 1/5)`) as a reflected-padding margin. `preprocess_causal()` reports the same ~756-day span as `burn_in_samples` — a warm-up period to treat as unreliable, not act on, but not discard either (the filter needs that history to build its internal state before its output stabilizes).

---

## Window length considerations

Windows of **12 months (≈252 days)** or **24 months (≈504 days)** are both acceptable given the global filtering strategy. The tradeoff:

- **12 months**: higher temporal resolution, captures non-stationarity on shorter scales, but fewer data points per OU fit.
- **24 months**: more stable OU parameter estimates within each window, at the cost of temporal resolution.

The OU model fitted within each window estimates a single mean-reversion rate θ, which should be understood as an effective parameter averaged over the full passband (1 week to 1 year).

One additional consideration for the causal path: if windows are meant to represent "what would have been knowable in real time," each window's OU fit should only ever use `preprocess_causal()`'s output up to and including the window's own end date — which is already how the backward-anchored, `WINDOW_TIME='end'` window construction works. See `1_README_TS_Processing.md` §9.
