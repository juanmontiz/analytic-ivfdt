# HCP fMRI Preprocessing & Frequency Estimation Pipeline
## `Compute_Hopf_Freq_HCP_dk62_subs_v3.ipynb` + `functions_psd_peak_freq_v1.py`

---

## Overview

Each HCP subject's BOLD time series (parcellated with Desikan-Killiany 62-region atlas) is:
1. Preprocessed (detrend → demean → z-score → bandpass filter) per parcel
2. Passed to a full-length FFT periodogram to estimate the power spectral density (PSD)
3. The dominant (peak) frequency per parcel is extracted via argmax + parabolic interpolation

This pipeline runs over all 8 HCP conditions: EMOTION, GAMBLING, LANGUAGE, MOTOR, RELATIONAL, REST1, SOCIAL, WM.

---

## 1. Data Input

```python
TS_full = ts_data['ts_task_raw']   # shape: (NSUB, NPARCELS, T_total)
```

- **NSUB** = 968 common subjects
- **NPARCELS** = 62 (Desikan-Killiany atlas)
- **T_total** = number of TRs (varies by task; see table in §5)
- **TR** = 0.72 s (HCP fMRI sampling interval)
- **Nyquist frequency:** `fnq = 1/(2·TR) = 0.6944 Hz`

---

## 2. Preprocessing Pipeline (per parcel)

Applied inside the subject × parcel loop. For each parcel signal `ts[par]` of length T:

```python
# Step 1: Linear detrending
detrended = detrend(ts[par])

# Step 2: Demean + z-score
x[par] = (detrended - np.mean(detrended)) / np.std(detrended)

# Step 3: Zero-phase bandpass filter (SOS form)
tss[sub, par] = sosfiltfilt(sos, x[par])
```

### Step 1 — Detrending

`scipy.signal.detrend` (default `type='linear'`) removes the best-fit straight line from the
signal. This eliminates slow scanner drift and the DC offset simultaneously.

After detrending, the residual mean is ≈ 0 (since the linear fit absorbs the mean).

### Step 2 — Demean + Z-score

```python
x = (detrended - mean(detrended)) / std(detrended)
```

The explicit demean after `detrend` ensures the mean is *exactly* zero (not just ≈ 0).
Dividing by `std(detrended)` normalizes amplitude across parcels — necessary because
parcels can differ in BOLD signal variance. The `std` is computed from the detrended signal
before the explicit demean; since residual mean ≈ 0 after detrend, this is equivalent to
computing std of the fully preprocessed signal.

**Note:** After filtering in Step 3, the signal is no longer unit-variance. Z-scoring before
filtering is standard for fMRI preprocessing and does not affect peak frequency estimates
(which are scale-invariant).

### Step 3 — Bandpass Filter

See §3 for full filter details. The filter is designed once outside the loop and applied to
each preprocessed parcel signal.

---

## 3. Bandpass Filter

### Parameters

```python
TR  = 0.72            # fMRI sampling interval (s)
fnq = 1 / (2 * TR)   # Nyquist frequency = 0.6944 Hz
flp = 0.008           # Low cutoff  (Hz)
fhi = 0.08            # High cutoff (Hz)

Wn  = [flp / fnq, fhi / fnq]   # Normalized: ≈ [0.01152, 0.11520]
sos = butter(2, Wn, btype='band', output='sos')
```

- **Type:** 2nd-order Butterworth bandpass
- **Passband:** 0.008–0.08 Hz (standard fMRI low-frequency BOLD range)
- **Normalized cutoffs:** Wn ≈ [0.0115, 0.1152] relative to Nyquist
- **Application:** `sosfiltfilt` → zero-phase → effective order = **4**

### Why SOS form?

The `output='sos'` argument makes `butter` return **second-order sections** instead of
the `(b, a)` transfer function coefficients. For filters with low normalized cutoffs
(like `Wn[0] ≈ 0.0115` here), the `(b, a)` representation can accumulate floating-point
errors during filtering. The SOS representation chains multiple 2nd-order filters and is
always numerically more stable.

```python
# Old (potentially unstable):
bfilt, afilt = butter(2, Wn, btype='band')
tss[sub, par] = filtfilt(bfilt, afilt, x[par])

# New (numerically stable, drop-in replacement):
sos = butter(2, Wn, btype='band', output='sos')
tss[sub, par] = sosfiltfilt(sos, x[par])
```

`sosfiltfilt` is the SOS-form equivalent of `filtfilt`: same zero-phase property,
better arithmetic precision.

### Zero-phase filtering (filtfilt / sosfiltfilt)

Applying the filter forward-then-backward (zero-phase) doubles the effective filter order
from 2 to **4** and introduces no phase distortion. This is critical for fMRI preprocessing
where phase alignment across parcels matters.

### Edge effects

`sosfiltfilt` pads the signal at both ends before filtering (default: `padlen ≈ 3 × filter_order`).
For a 2nd-order SOS filter this is ~12 samples. Consequence:

| Task | T (TRs) | Padding (samples) | Fraction affected |
|------|---------|------------------|------------------|
| EMOTION | 176 | ~12 | ~7% |
| REST1 | 1200 | ~12 | ~1% |

For short task runs (especially EMOTION), the first and last ~12 timepoints of the filtered
signal are influenced by boundary padding and should be interpreted with caution.

---

## 4. PSD Estimation & Peak Frequency

Function: `psd_peak_freq_hybrid` in `functions_psd_peak_freq_v1.py`

```python
f_diff_group, psd_group, f_diff_sub, psd_sub, freqs = \
    psd_peak_freq_hybrid(tss, TR, zero_pad=4, fmin=flp, fmax=fhi,
                         use_gauss_smooth=True, gauss_sigma=0.01)
```

### 4.1 FFT Periodogram

For each subject × parcel signal of length T:

```python
fft_vals = fft(ts_data, n=nfft)
psd = (|fft_vals[:nfft//2]|²) / (NT / TR)
```

This is a **full-length periodogram** (not Welch-segmented). Using the complete time series
gives the finest possible frequency resolution for the data length.

The normalization `/ (NT / TR)` gives units of power per Hz (consistent with physical PSD
definition).

### 4.2 Zero-Padding (`zero_pad=4`)

```python
nfft = 2 ** ceil(log2(NT * zero_pad))
df   = (1/TR) / nfft          # frequency bin spacing (Hz)
```

Zero-padding appends zeros to the signal before FFT. This **does not add spectral
information** — it interpolates the spectrum onto a finer frequency grid, giving the
parabolic interpolation (§4.4) better-anchored points to work with.

**Bin count in passband [0.008, 0.08 Hz] (width = 0.072 Hz):**

| Task | T | `zp=1` nfft | df (Hz) | bins | `zp=4` nfft | df (Hz) | bins |
|------|---|-------------|---------|------|-------------|---------|------|
| EMOTION | 176 | 256 | 0.00542 | **13** | 1024 | 0.00135 | 53 |
| GAMBLING | 253 | 256 | 0.00542 | **13** | 1024 | 0.00135 | 53 |
| RELATIONAL | 232 | 256 | 0.00542 | **13** | 1024 | 0.00135 | 53 |
| SOCIAL | 274 | 512 | 0.00271 | 27 | 1024 | 0.00135 | 53 |
| MOTOR | 284 | 512 | 0.00271 | 27 | 1024 | 0.00135 | 53 |
| LANGUAGE | 316 | 512 | 0.00271 | 27 | 2048 | 0.000677 | 106 |
| WM | 405 | 512 | 0.00271 | 27 | 2048 | 0.000677 | 106 |
| REST1 | 1200 | 2048 | 0.000677 | 106 | 8192 | 0.000169 | 426 |

With `zero_pad=1`, EMOTION/GAMBLING/RELATIONAL have only **13 bins** in the entire passband
— too coarse for reliable parabolic interpolation. `zero_pad=4` gives ≥53 bins for all tasks.

**Memory cost** (NSUB=968, NPARCELS=62, float64):

| Task | zero_pad | nfft/2 | RAM |
|------|----------|--------|-----|
| REST1 | 1 | 1024 | ~490 MB |
| REST1 | 4 | 4096 | ~1.9 GB |
| REST1 | 8 | 8192 | ~3.9 GB |

`zero_pad=4` balances resolution and memory.

### 4.3 Gaussian Smoothing

```python
sigma_bins = gauss_sigma / df   # convert 0.01 Hz → bins
Pxx = gaussian_filter1d(psd, sigma=sigma_bins, mode='nearest')
```

Applied to each parcel's raw periodogram before peak-finding. Smoothing reduces noise
sensitivity and replicates the MATLAB reference implementation. `sigma=0.01 Hz` is a mild
smoothing (~7 bins at `zero_pad=4` for REST1, ~7 bins for EMOTION).

Smoothing is applied at **both subject and group levels**. The returned `psd_sub` and
`psd_group` arrays contain the **smoothed** PSD values.

### 4.4 Parabolic Interpolation

After finding the discrete argmax bin `idx` within [fmin, fmax]:

```python
y0, y1, y2 = Pxx[idx-1], Pxx[idx], Pxx[idx+1]
denom = y0 - 2*y1 + y2
delta = 0.0 if denom == 0 else 0.5 * (y0 - y2) / denom
delta = clip(delta, -0.5, 0.5)
freq_peak = freqs[idx] + delta * df
```

This fits a parabola through the three bins around the peak and analytically finds its
vertex — giving sub-bin frequency precision. The `clip` prevents overshooting to an
adjacent bin in noisy spectra.

### 4.5 Group-level Aggregation

1. **Subject-level:** peak frequency estimated from each subject's smoothed PSD
2. **Group PSD:** mean of all subjects' raw periodograms → then smoothed
3. **Group peak:** parabolic interpolation applied to the group-mean smoothed PSD

---

## 5. Frequency Resolution Limits

Zero-padding refines the interpolation grid but cannot exceed the **Rayleigh resolution**
— the fundamental spectral resolution set by signal length:

```
Δf_Rayleigh = 1 / (NT × TR)
```

| Task | T (TRs) | Duration (s) | Δf_Rayleigh (Hz) | Notes |
|------|---------|-------------|-----------------|-------|
| EMOTION | 176 | 127 | 0.0079 | ≈ lower band edge |
| GAMBLING | 253 | 182 | 0.0055 | |
| RELATIONAL | 232 | 167 | 0.0060 | |
| SOCIAL | 274 | 197 | 0.0051 | |
| MOTOR | 284 | 205 | 0.0049 | |
| LANGUAGE | 316 | 228 | 0.0044 | |
| WM | 405 | 292 | 0.0034 | |
| REST1 | 1200 | 864 | 0.0012 | best resolution |

**Key implication:** For EMOTION, Δf_Rayleigh ≈ 0.008 Hz — roughly equal to the entire
lower portion of the passband. Two peaks separated by less than 0.008 Hz cannot be
resolved, regardless of zero-padding or smoothing parameters. Peak frequency estimates
from short task runs carry inherent uncertainty of this order.

---

## 6. Outputs

Per task, two `.mat` files are saved:

### `Freqs_{TASK}_TS_prepro_dk62.mat`

| Variable | Shape | Description |
|----------|-------|-------------|
| `f_diff_group` | (62,) | Peak frequency per parcel, group PSD |
| `f_diff_sub` | (968, 62) | Peak frequency per subject × parcel |
| `psd_group` | (62, N_freqs) | Smoothed group PSD, trimmed to [flp, fhi] |
| `psd_sub` | (968, 62, N_freqs) | Smoothed subject PSD, trimmed to [flp, fhi] |
| `freqs` | (N_freqs,) | Frequency vector for PSD arrays |
| `fce` | (62, 62) | Group-mean FC (Pearson correlation) |
| `fce_sub` | (968, 62, 62) | Per-subject FC |

### `TS_prepro_{TASK}_dk62.mat`

| Variable | Description |
|----------|-------------|
| `ts_task_prepro` | Preprocessed time series (968 × 62 × T) |
| `subject_ids` | Original HCP subject indices |
| `prepro_readme` | Human-readable preprocessing description string |

---

## 7. Summary & Recommendations

| Aspect | Current setting | Status | Notes |
|--------|----------------|--------|-------|
| Filter type | Butterworth, order 2, 0.008–0.08 Hz | ✓ Standard | Conventional for fMRI |
| Filter form | SOS (`output='sos'`) + `sosfiltfilt` | ✓ Stable | Replaced `(b,a)` + `filtfilt` |
| Zero-phase | `sosfiltfilt` | ✓ Correct | Effective order = 4, no phase distortion |
| Preprocessing order | detrend → demean → z-score → bandpass | ✓ Conventional | |
| z-score denominator | std of detrended signal | ✓ Harmless | Residual mean ≈ 0 after detrend |
| `zero_pad` | 4 | ✓ Recommended | Upgraded from 1; ≥53 bins/band for all tasks |
| Gaussian smoothing | sigma=0.01 Hz | ✓ Mild | Matches MATLAB reference |
| Edge effects (short T) | ~12 samples each end | ⚠ Caution | ~7% of EMOTION run |
| EMOTION freq. precision | Δf_Rayleigh ≈ 0.008 Hz | ⚠ Caution | Fundamental limit of 176-TR runs |
