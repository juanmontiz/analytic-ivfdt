# Wake/Sleep fMRI Preprocessing & Frequency Estimation Pipeline
## `Compute_Hopf_Freq_WakeSleep_dk62_subs.ipynb` + `functions_psd_peak_freq_v1.py`

Adapted from the HCP version of this step (`../../../neuro_HCP/00_HCP_TS_and_Hopf_parameters/1_Freqs_Python_HCP_dk62/`).
The method is the same; the data differ in TR, parcellation, cohort size and, above all,
in that recording length varies from subject to subject.

---

## Overview

Each subject's BOLD time series (parcellated with DK62, the 62 cortical Desikan–Killiany regions of DBS80) is:
1. Preprocessed (detrend → demean → z-score → bandpass filter) per parcel
2. Passed to a full-length FFT periodogram to estimate the power spectral density (PSD)
3. The dominant (peak) frequency per parcel is extracted via argmax + parabolic interpolation

The notebook runs over four conditions: W (wake) and the sleep stages N1, N2, N3. The
downstream pipeline (`01_…` to `09_…`) uses W and N3.

---

## 1. Data Input

```python
ts_data = sio.loadmat(f'{DATA_DIR}TS_{TASK}_{parcellation}_min200.mat')   # parcellation = 'dk62'
TS_X = [np.asarray(ts, dtype=float).squeeze() for ts in np.ravel(ts_data[f'TS_{TASK}'])]
```

- `TS_{TASK}` is a MATLAB cell array: one `(NPARCELS, T_i)` matrix per subject. **`T_i` differs
  across subjects**, so the series are kept as a Python list, never stacked into a 3D array.
- **NPARCELS** = 62 (DK62)
- **Subjects:** 15 per condition (17 in N2); the `_min200` input files contain only
  recordings of at least 200 volumes
- **TR** = 2.08 s; **Nyquist frequency:** `fnq = 1/(2·TR) ≈ 0.240 Hz`
- `min_timepoints` (default 0) can drop further short recordings; dropped subjects are printed.

Recording lengths in the saved preprocessed files (`TS_prepro_{COND}_dk62.mat`, key `ts_lengths`):

| Condition | Subjects | T (volumes), min / median / max | Shortest recording |
|---|---|---|---|
| W  | 15 | 208 / 354 / 768 | 433 s |
| N1 | 15 | 203 / 275 / 347 | 422 s |
| N2 | 17 | 203 / 426 / 698 | 422 s |
| N3 | 15 | 224 / 534 / 1002 | 466 s |

---

## 2. Preprocessing Pipeline (per parcel)

Applied inside the subject × parcel loop, each subject at its own full length. For each
parcel signal `ts[par]` of length `T_i`:

```python
# Step 1: Linear detrending
detrended = detrend(ts[par])

# Step 2: Demean + z-score
x[par] = (detrended - np.mean(detrended)) / np.std(detrended)

# Step 3: Zero-phase bandpass filter (SOS form)
tss[sub][par] = sosfiltfilt(sos, x[par])
```

Per-subject FC (`np.corrcoef`) is computed on the preprocessed series and averaged over
subjects for the group FC.

### Step 1 — Detrending

`scipy.signal.detrend` (default `type='linear'`) removes the best-fit straight line from the
signal. This eliminates slow scanner drift and the DC offset simultaneously.

### Step 2 — Demean + Z-score

The explicit demean after `detrend` ensures the mean is exactly zero. Dividing by
`std(detrended)` normalizes amplitude across parcels. After filtering in Step 3 the signal is
no longer unit-variance; this does not affect peak frequency estimates, which are
scale-invariant.

### Step 3 — Bandpass Filter

See §3. The filter is designed once outside the loop.

---

## 3. Bandpass Filter

### Parameters

```python
TR  = 2.08            # fMRI sampling interval (s)
fnq = 1 / (2 * TR)    # Nyquist frequency ≈ 0.240 Hz
flp, fhi = 0.008, 0.08
Wn  = [flp / fnq, fhi / fnq]   # Normalized: [0.0333, 0.333]
sos = butter(2, Wn, btype='band', output='sos')
```

- **Type:** 2nd-order Butterworth bandpass
- **Passband:** 0.008–0.08 Hz (standard fMRI low-frequency BOLD range; the same band as HCP)
- **Normalized cutoffs:** Wn = [0.0333, 0.333] relative to Nyquist
- **Application:** `sosfiltfilt` → zero-phase → effective order = **4**

### Why SOS form?

`output='sos'` returns second-order sections instead of `(b, a)` coefficients. For low
normalized cutoffs the `(b, a)` form can accumulate floating-point error; SOS is always
numerically more stable. With TR = 2.08 s the normalized cutoffs are about 3× higher than in
HCP (TR = 0.72 s), so the margin is larger here, but the SOS form is kept.

### Zero-phase filtering (sosfiltfilt)

Forward-then-backward filtering doubles the effective order from 2 to **4** and introduces no
phase distortion, which matters because phase alignment across parcels enters FC and the
lagged covariance.

### Edge effects

`sosfiltfilt` pads the signal at both ends (default `padlen ≈ 3 × filter_order`), about 12
samples for this filter. With the shortest recordings (203–224 volumes) that is about 6% of
the series at each end; for the longest (up to 1002 volumes) about 1%.

---

## 4. PSD Estimation & Peak Frequency

Function: `psd_peak_freq_hybrid` in `functions_psd_peak_freq_v1.py` (algorithm details in
`PSD_peak_freq_hybrid_documentation.md`).

```python
zero_pad = 4
nfft_common = int(2 ** int(np.ceil(np.log2(max(T_lens) * zero_pad))))
f_diff_group, psd_group, f_diff_sub, psd_sub, freqs = psd_peak_freq_hybrid(
    tss, TR, zero_pad=zero_pad, fmin=flp, fmax=fhi,
    use_gauss_smooth=True, gauss_sigma=0.01, nfft=nfft_common)
```

### 4.1 FFT Periodogram

Full-length periodogram per subject × parcel (not Welch-segmented), normalized to power
per Hz.

### 4.2 Common FFT length (`nfft_common`)

Because recording lengths differ, every subject of a condition is transformed with the
**same** `nfft`, set by the longest recording and `zero_pad = 4`. All subjects then share one
frequency grid, which the group PSD (a mean over subjects) requires. Shorter recordings are
simply zero-padded further; zero-padding interpolates the spectrum but adds no information.

| Condition | `nfft_common` | df (Hz) | bins in [0.008, 0.08] Hz |
|---|---|---|---|
| W  | 4096 | 0.000117 | 613 |
| N1 | 2048 | 0.000235 | 306 |
| N2 | 4096 | 0.000117 | 613 |
| N3 | 4096 | 0.000117 | 613 |

### 4.3 Gaussian Smoothing

```python
sigma_bins = gauss_sigma / df   # 0.01 Hz -> bins
Pxx = gaussian_filter1d(psd, sigma=sigma_bins, mode='nearest')
```

Applied to each periodogram before peak-finding, at both subject and group level;
`sigma = 0.01 Hz` is about 85 bins on a 4096-point grid (43 for N1). The saved `psd_sub`
and `psd_group` are the smoothed PSDs.

### 4.4 Parabolic Interpolation

After finding the discrete argmax bin `idx` within [fmin, fmax], a parabola through the three
bins around it gives a sub-bin peak frequency (`delta` clipped to ±0.5 bins).

### 4.5 Group-level Aggregation

1. **Subject-level:** peak frequency from each subject's smoothed PSD
2. **Group PSD:** mean of all subjects' raw periodograms (common grid, §4.2), then smoothed
3. **Group peak:** parabolic interpolation on the group-mean smoothed PSD

---

## 5. Frequency Resolution Limits

Zero-padding refines the grid but cannot exceed the **Rayleigh resolution** set by each
recording's own length:

```
Δf_Rayleigh = 1 / (T_i × TR)
```

With T between about 200 and 1000 volumes at TR = 2.08 s (422–2084 s), Δf_Rayleigh ranges from
about 0.0025 Hz (shortest recordings) to 0.0005 Hz (longest). The shortest recordings here
are longer in time than every HCP task run, so the limit is well below the 0.008 Hz lower band
edge in every subject. It differs across subjects, however: the peak-frequency precision of a
subject follows its own recording length, not the common grid.

---

## 6. Outputs

Per condition, two `.mat` files are saved:

### `Freqs_{COND}_TS_prepro_dk62.mat`

| Variable | Shape | Description |
|----------|-------|-------------|
| `f_diff_group` | (62,) | Peak frequency per parcel, group PSD |
| `f_diff_sub` | (n_sub, 62) | Peak frequency per subject × parcel |
| `psd_group` | (62, N_freqs) | Smoothed group PSD, trimmed to [flp, fhi], float32 |
| `psd_sub` | (n_sub, 62, N_freqs) | Smoothed subject PSD, trimmed to [flp, fhi], float32 |
| `freqs` | (N_freqs,) | Frequency vector for the PSD arrays |
| `fce` | (62, 62) | Group-mean FC (Pearson correlation) |
| `fce_sub` | (n_sub, 62, 62) | Per-subject FC |

### `TS_prepro_{COND}_dk62.mat` (when `SAVE_TS = True`)

| Variable | Description |
|----------|-------------|
| `ts_task_prepro` | Preprocessed time series, cell array: one (62, T_i) matrix per subject |
| `ts_lengths` | T_i per subject |
| `removed_subjects` | Subjects removed upstream or by `min_timepoints` |
| `prepro_readme` | Human-readable preprocessing description string |

---

## 7. Summary of settings

| Aspect | Setting | Notes |
|--------|---------|-------|
| Filter | Butterworth, order 2, 0.008–0.08 Hz | Same band as HCP |
| Filter form | SOS (`output='sos'`) + `sosfiltfilt` | Zero-phase, effective order 4 |
| Preprocessing order | detrend → demean → z-score → bandpass | Per subject at full length |
| `zero_pad` | 4, with one `nfft` per condition (longest recording) | Common frequency grid for the group PSD |
| Gaussian smoothing | sigma = 0.01 Hz | Matches the MATLAB reference |
| Edge effects | ~12 samples each end | ~6% of the shortest recordings |
| Frequency precision | Δf_Rayleigh = 1/(T_i·TR), 0.0005–0.0025 Hz | Varies by subject with recording length |
