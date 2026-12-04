# PSD Peak Frequency Estimation: Hybrid Method

## Overview

The `psd_peak_freq_hybrid` function estimates the **dominant oscillation frequency** in fMRI BOLD time series data by computing the Power Spectral Density (PSD) and finding the frequency with maximum power. 

This method is specifically designed for **resting-state fMRI data** where peak frequencies typically fall in the **0.008–0.08 Hz range**.

---

## Motivation: Why a Hybrid Method?

This function combines the best aspects of two different approaches:

| Method | Approach | Pros | Cons |
|--------|----------|------|------|
| **Python (Welch)** | Segmented FFT with averaging | Reduces variance | Poor frequency resolution (segments are short) |
| **MATLAB** | Full-length FFT + Gaussian smoothing | Good frequency resolution | No sub-bin precision |
| **Hybrid (This)** | Full-length FFT + interpolation + optional smoothing | Best of both worlds | — |

### Key Design Decisions

1. **Full time series length** (not segmented) → preserves frequency resolution
2. **Zero-padding** → finer frequency grid for accurate peak localization
3. **Parabolic interpolation** → sub-bin precision (better than discrete bins)
4. **Optional Gaussian smoothing** → noise robustness (matches MATLAB behavior)

---

## Function Signature

```python
def psd_peak_freq_hybrid(ts, TR, zero_pad=8, fmin=0.008, fmax=0.08,
                         use_gauss_smooth=True, gauss_sigma=0.01, nfft=None):
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `ts` | ndarray or list | — | Time series: `(NSUB, NPARCELS, NTIMEPOINTS)`, `(NPARCELS, NTIMEPOINTS)`, or a ragged list / object array of `(NPARCELS, T_i)` arrays, one per subject (Wake/Sleep: `T_i` differs across subjects) |
| `TR` | float | — | Repetition time in seconds (Wake/Sleep: 2.08 s) |
| `zero_pad` | int | `8` | Zero-padding factor for FFT. Higher = finer frequency grid |
| `fmin` | float | `0.008` | Minimum frequency for peak search (Hz) |
| `fmax` | float | `0.08` | Maximum frequency for peak search (Hz) |
| `use_gauss_smooth` | bool | `True` | Whether to apply Gaussian smoothing to PSD |
| `gauss_sigma` | float | `0.01` | Standard deviation for Gaussian smoothing (Hz) |
| `nfft` | int or None | `None` | FFT length. `None`: `2**ceil(log2(T_max * zero_pad))` from the longest subject. Pass a value to force a common frequency grid (the Wake/Sleep notebook passes `nfft_common`, see `FILTER_PIPELINE_NOTES.md` §4.2) |

### Returns

| Return Value | Shape | Description |
|--------------|-------|-------------|
| `freq_refined_group` | `(NPARCELS,)` | Peak frequency per parcel (from mean PSD across subjects) |
| `psd_group` | `(NPARCELS, N_freqs)` | Mean PSD across subjects for each parcel |
| `freq_refined_sub` | `(NSUB, NPARCELS)` | Peak frequency per subject and parcel |
| `psd_sub` | `(NSUB, NPARCELS, N_freqs)` | PSD per subject and parcel |
| `freqs` | `(N_freqs,)` | Frequency vector corresponding to PSD values |

---

## Algorithm: Step-by-Step

### Step 1: Input Validation and Setup

```python
if isinstance(ts, (list, tuple)) or (isinstance(ts, np.ndarray) and ts.dtype == object):
    subjects = [np.atleast_2d(np.asarray(t, dtype=float)) for t in ts]   # ragged
    NTs = [t.shape[1] for t in subjects]
else:
    x = x_to_3d(ts)                      # (NSUB, NPARCELS, NT)
    subjects = [x[i] for i in range(x.shape[0])]
    NTs = [x.shape[2]] * x.shape[0]
fs = 1.0 / TR    # Sampling frequency
```

A ragged list (one `(NPARCELS, T_i)` array per subject) is kept as is; a 2D or 3D array is
reshaped to 3D. All subjects must have the same number of parcels. Each subject's
periodogram uses its own length `T_i`.

---

### Step 2: FFT Size Calculation

```python
if nfft is None:
    nfft = int(2 ** (int(np.ceil(np.log2(max(NTs) * zero_pad)))))
```

This computes the **next power of 2** that accommodates the zero-padded **longest**
signal, so every subject shares one frequency grid.

**Example (Wake/Sleep, W):**
- longest recording `T_max = 768` volumes
- `zero_pad = 4`
- `T_max * zero_pad = 3072`
- `nfft = 4096` (next power of 2)

**Why power of 2?** FFT is most efficient for lengths that are powers of 2.

---

### Step 3: Frequency Vector

```python
df = fs / nfft
freqs_full = np.fft.fftfreq(nfft, d=TR)[:nfft//2]
```

- `df` = frequency resolution (bin spacing)
- `freqs_full` = frequency values for each FFT bin

**Example (Wake/Sleep):**
- `TR = 2.08 s` → `fs ≈ 0.481 Hz`
- `nfft = 4096`
- `df = 0.481 / 4096 ≈ 0.000117 Hz` (grid spacing; the true resolution is set by each
  recording's length, `1/(T_i·TR)`)

---

### Step 4: Loop Over Subjects and Parcels

For each subject and parcel:

#### 4a: Remove DC Component

```python
ts_data = x[sub, parcel] - np.mean(x[sub, parcel])
```

Subtracting the mean removes the DC component (0 Hz), which would otherwise dominate the PSD.

---

#### 4b: Compute PSD via FFT

```python
fft_vals = fft(ts_data, n=nfft)
psd = (np.abs(fft_vals[:nfft//2])**2) / (NT / TR)
```

This computes the **periodogram**:
1. FFT of the time series (zero-padded to `nfft`)
2. Take magnitude squared
3. Normalize by effective noise bandwidth `(NT / TR)`

**Note:** Only positive frequencies are kept (`[:nfft//2]`).

---

#### 4c: Apply Gaussian Smoothing (Optional)

```python
if use_gauss_smooth:
    sigma_bins = gauss_sigma / df
    Pxx = gaussfilt(psd, sigma_bins)
else:
    Pxx = psd
```

- `sigma_bins` converts the smoothing width from Hz to FFT bins
- `gaussfilt` applies a 1D Gaussian filter
- This smooths the PSD curve, reducing noise-induced peak jitter

**Why smooth?** fMRI PSD can be noisy; smoothing helps find the true spectral peak rather than noise spikes.

---

#### 4d: Find Peak Frequency with Parabolic Interpolation

```python
# Find the frequency band of interest
mask = (f >= fmin) & (f <= min(fmax, fs/2 - 1e-12))

# Find the discrete peak
idx_rel = np.argmax(Pxx[mask])
idx = np.arange(len(f))[mask][idx_rel]

# Parabolic interpolation for sub-bin precision
if 1 <= idx <= len(f)-2:
    y0, y1, y2 = Pxx[idx-1], Pxx[idx], Pxx[idx+1]
    denom = (y0 - 2*y1 + y2)
    delta = 0.0 if denom == 0 else 0.5 * (y0 - y2) / denom
    delta = np.clip(delta, -0.5, 0.5)
    freq_refined = f[idx] + delta * (f[1]-f[0])
else:
    freq_refined = f[idx]
```

**Parabolic interpolation explained:**

```
        * (idx-1, y0)
       / \
      /   \
     /     * (idx, y1)  ← discrete peak
    /     /
   /     /
  * (idx+1, y2)
```

A parabola is fit through the peak and its two neighbors. The vertex of this parabola gives a **sub-bin estimate** of the true peak frequency.

**Formula:**
```
delta = 0.5 * (y0 - y2) / (y0 - 2*y1 + y2)
freq_refined = f[idx] + delta * df
```

Where `delta` is the fractional bin offset (clamped to [-0.5, 0.5]).

---

### Step 5: Group-Level Analysis

```python
psd_group = psd_sub.mean(axis=0)  # Average across subjects
```

The group PSD is the mean of individual subject PSDs.

**If smoothing is enabled:**
```python
if use_gauss_smooth:
    sigma_bins = gauss_sigma / df
    psd_group_smooth = np.zeros_like(psd_group)
    for parcel in range(NPARCELS):
        psd_group_smooth[parcel] = gaussfilt(psd_group[parcel], sigma_bins)
    psd_group = psd_group_smooth
```

The group PSD is also smoothed (same parameters as subject-level).

---

### Step 6: Group Peak Frequency

```python
freq_refined_group = np.zeros(NPARCELS)
for parcel in range(NPARCELS):
    Pmean = psd_group[parcel]
    mask = (freqs >= fmin) & (freqs <= min(fmax, fs/2 - 1e-12))
    idx_rel = np.argmax(Pmean[mask])
    idx = np.arange(len(freqs))[mask][idx_rel]
    
    # Parabolic interpolation (same as subject-level)
    if 1 <= idx <= len(freqs)-2:
        y0, y1, y2 = Pmean[idx-1], Pmean[idx], Pmean[idx+1]
        denom = (y0 - 2*y1 + y2)
        delta = 0.0 if denom == 0 else 0.5 * (y0 - y2) / denom
        freq_refined = freqs[idx] + delta * (freqs[1]-freqs[0])
    else:
        freq_refined = freqs[idx]
    
    freq_refined_group[parcel] = freq_refined
```

Peak detection is repeated on the **group-average PSD** using the same parabolic interpolation.

---

## Comparison with Other Methods

### vs. Welch's Method

| Aspect | Welch | Hybrid |
|--------|-------|--------|
| **Segment length** | `NT//8` (short) | `NT` (full) |
| **Frequency resolution** | Poor (~0.005 Hz) | Excellent (~0.0002 Hz) |
| **Variance** | Low (averaging) | Moderate |
| **Peak precision** | Good (interpolation) | Excellent (interpolation + fine grid) |

**Why Welch is suboptimal for fMRI:**
- fMRI peak frequencies are very low (0.01–0.05 Hz)
- Short segments → poor resolution at low frequencies
- Example: 22-sample segments → 0.06 Hz bin spacing (too coarse!)

---

### vs. MATLAB Implementation

| Aspect | MATLAB | Hybrid |
|--------|--------|--------|
| **FFT length** | Full `NT` | Full `NT` (zero-padded) |
| **Smoothing** | Gaussian (always) | Gaussian (optional) |
| **Peak detection** | Discrete bin max | Parabolic interpolation |
| **Frequency precision** | Limited to bins | Sub-bin precision |

**Hybrid advantages:**
- Parabolic interpolation → better peak precision
- Zero-padding → finer frequency grid
- Optional smoothing → flexibility

---

## Usage Examples

### Basic Usage

```python
from functions_psd_peak_freq_v1 import psd_peak_freq_hybrid

# Load your data: a list of (parcels, T_i) arrays, one per subject
d = sio.loadmat('TS_prepro_W_dk62.mat')
ts_data = [np.asarray(t, dtype=float).squeeze() for t in np.ravel(d['ts_task_prepro'])]

# Compute peak frequencies
freq_group, psd_group, freq_sub, psd_sub, freqs = psd_peak_freq_hybrid(
    ts_data,
    TR=2.08,           # Wake/Sleep TR
    zero_pad=4,
    fmin=0.008,
    fmax=0.08
)

print(f"Mean peak frequency: {freq_group.mean():.4f} Hz")
```

### With Gaussian Smoothing (MATLAB-like)

```python
freq_group, psd_group, freq_sub, psd_sub, freqs = psd_peak_freq_hybrid(
    ts_data,
    TR=2.08,
    use_gauss_smooth=True,   # Enable smoothing
    gauss_sigma=0.01         # 0.01 Hz smoothing width
)
```

### Compare Methods

```python
# Welch method
freq_welch, _, _, _, _ = psd_peak_freq_welch(ts_data, TR, fmin=0.008, fmax=0.08)

# Hybrid without smoothing
freq_hybrid, _, _, _, _ = psd_peak_freq_hybrid(ts_data, TR, fmin=0.008, fmax=0.08)

# Hybrid with smoothing
freq_hybrid_gauss, _, _, _, _ = psd_peak_freq_hybrid(
    ts_data, TR, use_gauss_smooth=True, fmin=0.008, fmax=0.08
)

print(f"Welch mean:        {freq_welch.mean():.4f} Hz")
print(f"Hybrid mean:       {freq_hybrid.mean():.4f} Hz")
print(f"Hybrid+Gauss mean: {freq_hybrid_gauss.mean():.4f} Hz")
```

---

## Parameter Tuning Guide

### `zero_pad`: Frequency Grid Density

| Value | Use Case |
|-------|----------|
| `1` | No zero-padding (coarse grid) |
| `4` | Moderate padding (good balance) |
| `8` | Fine grid (recommended for fMRI) |
| `16+` | Very fine grid (diminishing returns) |

**Recommendation:** `zero_pad=8` provides excellent resolution without excessive computation.

---

### `fmin`, `fmax`: Search Band

| Band | fmin | fmax | Use Case |
|------|------|------|----------|
| **Slow-5** | 0.01 | 0.027 | Very slow fluctuations |
| **Slow-4** | 0.027 | 0.073 | Classic resting-state |
| **Full LFO** | 0.008 | 0.08 | Standard fMRI analysis |
| **Extended** | 0.005 | 0.25 | Include higher frequencies |

**Recommendation:** For the Wake/Sleep BOLD data (as for HCP), use `fmin=0.008, fmax=0.08`.

---

### `gauss_sigma`: Smoothing Width

| Value | Effect |
|-------|--------|
| `0.005` | Light smoothing (preserve sharp peaks) |
| `0.01` | Moderate smoothing (recommended) |
| `0.02+` | Heavy smoothing (may blur peaks) |

**Recommendation:** `gauss_sigma=0.01` matches MATLAB's default behavior.

---

## Performance Considerations

### Memory Usage

- `psd_sub` shape: `(NSUB, NPARCELS, N_freqs)`
- Example: 970 subjects × 100 parcels × 4096 frequencies × 8 bytes ≈ **3.2 GB**

**Tip:** Process subjects in batches if memory is limited.

---

### Computation Time

- FFT: O(N log N) per subject per parcel
- Example: 970 × 100 × 715 samples ≈ **30 seconds** on modern CPU

**Tip:** Use `zero_pad=8` (not higher) for reasonable speed.

---

## Troubleshooting

### Problem: All peak frequencies are 0 Hz

**Cause:** `fmin` is too high or signal has no power in search band.

**Solution:** Check your PSD visually; adjust `fmin`/`fmax`.

---

### Problem: Peak frequencies are at `fmax`

**Cause:** True peak is above `fmax`; algorithm finds edge maximum.

**Solution:** Increase `fmax` or check for artifacts.

---

### Problem: Results differ from MATLAB

**Expected differences:**
- Hybrid uses parabolic interpolation (MATLAB uses discrete bins)
- Small differences (< 0.001 Hz) are normal

**Large differences indicate:**
- Different preprocessing (filtering, detrending)
- Different TR values
- Different search bands

---

## References

1. **Welch, P. D. (1967).** The use of fast Fourier transform for the estimation of power spectra. *IEEE Transactions on Audio and Electroacoustics*, 15(2), 70-73.

2. **Cordes, D., et al. (2001).** Mapping functionally related regions of brain with functional connectivity MR1. *American Journal of Neuroradiology*, 22(9), 1726-1734.

3. **Buzsáki, G., & Draguhn, A. (2004).** Neuronal oscillations in cortical networks. *Science*, 304(5679), 1926-1929.

---

## Changelog

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | 2024-02-25 | Initial implementation |
| 1.1 | 2024-02-25 | Fixed: Gaussian smoothing now applied to subject PSD (not just group) |

---

## See Also

- `psd_peak_freq_welch()` - Original Welch-based method
- `plot_all_comparison()` - Visualization function for method comparison
- `gaussfilt()` - Gaussian smoothing utility
