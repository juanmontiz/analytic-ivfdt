"""
Hybrid PSD Peak Frequency Estimation for fMRI Data

This module combines the best aspects of both the Python (Welch + interpolation)
and MATLAB (full-length FFT + Gaussian smoothing) approaches:

1. Uses FULL time series length for FFT (like MATLAB) - preserves frequency resolution
2. Applies parabolic interpolation for sub-bin peak localization (like Python)
3. Optional Gaussian smoothing for noise robustness (like MATLAB)

This is optimized for fMRI peak frequency estimation in the 0.008-0.08 Hz range.

Author: Generated for HCP Schaefer100 analysis
"""

import numpy as np
from scipy import signal
from scipy.fft import fft


def x_to_3d(ts):
    """
    Ensure ts has shape (NSUB, NPARCELS, NTIMEPOINTS).
    Accepts (NPARCELS, T) -> (1, NPARCELS, T).
    """
    ts = np.asarray(ts)
    if ts.ndim == 2:
        ts = ts[None, ...]  # add NSUB=1
    if ts.ndim != 3:
        raise ValueError("Input must be 2D (NPARCELS,T) or 3D (NSUB,NPARCELS,T).")
    return ts


def gaussfilt(x, sigma):
    """
    Apply Gaussian smoothing to a 1D signal.
    
    Parameters
    ----------
    x : ndarray
        1D signal to smooth
    sigma : float
        Standard deviation of Gaussian kernel (in same units as x)
    
    Returns
    -------
    y : ndarray
        Smoothed signal
    """
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(x, sigma=sigma, mode='nearest')


def psd_peak_freq_hybrid(ts, TR, zero_pad=8, fmin=0.008, fmax=0.08, 
                         use_gauss_smooth=True, gauss_sigma=0.01, nfft=None):
    """
    Compute peak frequencies and PSDs using full-length FFT with interpolation.
    
    This hybrid method:
    1. Uses the FULL time series for FFT (not segmented like Welch)
    2. Applies zero-padding for finer frequency grid
    3. Uses parabolic interpolation for sub-bin peak precision
    4. Optionally applies Gaussian smoothing for noise robustness
    
    Parameters
    ----------
    ts : array or list
        BOLD time series data. Either a 3D array of shape
        (NSUB, NPARCELS, NTIMEPOINTS), a 2D array (NPARCELS, NTIMEPOINTS),
        or a ragged list/object array of (NPARCELS, T_i) arrays (one per
        subject, T_i may differ across subjects).
    TR : float
        Sampling interval in seconds (e.g., 0.72s for HCP, 1.0s in your data).
    zero_pad : int, optional (default=8)
        Factor for zero-padding in FFT to refine frequency resolution.
        Higher values = finer frequency grid for interpolation.
    fmin, fmax : float, optional
        Frequency search bounds in Hz. Default: 0.008-0.08 Hz.
        For fMRI, typical range is 0.008-0.08 Hz.
    use_gauss_smooth : bool, optional (default=True)
        Whether to apply Gaussian smoothing to PSD (like MATLAB code).
    gauss_sigma : float, optional (default=0.01)
        Standard deviation for Gaussian smoothing in Hz.
    nfft : int or None, optional (default=None)
        FFT length. If None, computed from the longest subject as
        2**ceil(log2(T_max * zero_pad)). Pass an explicit value to force a
        common frequency grid when calling per subject with ragged lengths.
    
    Returns
    -------
    freq_refined_group : ndarray, shape (NPARCELS,)
        Peak frequency per parcel from mean PSD across subjects.
    psd_group : ndarray, shape (NPARCELS, N_freqs)
        Mean PSD across subjects for each parcel. 
        If use_gauss_smooth=True, this is the smoothed version.
    freq_refined_sub : ndarray, shape (NSUB, NPARCELS)
        Peak frequency per subject and parcel (computed from smoothed PSD if 
        use_gauss_smooth=True).
    psd_sub : ndarray, shape (NSUB, NPARCELS, N_freqs)
        PSD per subject and parcel. If use_gauss_smooth=True, this contains
        the smoothed PSD values.
    freqs : ndarray, shape (N_freqs,)
        Frequency vector corresponding to PSD values.
    
    Notes
    -----
    Key differences from standard Welch approach:
    - Uses FULL time series length (not segmented)
    - Better frequency resolution for low-frequency fMRI peaks
    - Parabolic interpolation provides sub-bin precision
    
    Comparison with MATLAB code:
    - Same full-length FFT approach
    - Adds parabolic interpolation (MATLAB uses discrete bins only)
    - Optional Gaussian smoothing matches MATLAB's gaussfilt
    """
    # Accept ragged list / object array of per-subject (NPARCELS, T_i) arrays
    if isinstance(ts, (list, tuple)) or (isinstance(ts, np.ndarray) and ts.dtype == object):
        subjects = [np.atleast_2d(np.asarray(t, dtype=float)) for t in ts]
        NSUB = len(subjects)
        NPARCELS = subjects[0].shape[0]
        if any(t.shape[0] != NPARCELS for t in subjects):
            raise ValueError('All subjects must have the same number of parcels.')
        NTs = [t.shape[1] for t in subjects]
    else:
        x = x_to_3d(ts)
        NSUB, NPARCELS, NT = x.shape
        subjects = [x[i] for i in range(NSUB)]
        NTs = [NT] * NSUB
    fs = 1.0 / TR
    
    # Use FULL time series length (NOT segmented like Welch!)
    # This preserves frequency resolution for low-frequency fMRI peaks
    if nfft is None:
        nfft = int(2 ** (int(np.ceil(np.log2(max(NTs) * zero_pad)))))
    
    # Frequency resolution
    df = fs / nfft
    freqs_full = np.fft.fftfreq(nfft, d=TR)[:nfft//2]
    
    # Allocate storage
    freq_refined_sub = np.zeros((NSUB, NPARCELS))
    psd_sub = None
    psd_sub_smooth = None  # Store smoothed PSD separately if requested
    freqs = None

    # Loop over subjects and parcels
    for sub in range(NSUB):
        NT = NTs[sub]
        for parcel in range(NPARCELS):
            # Remove mean (DC component)
            ts_data = subjects[sub][parcel] - np.mean(subjects[sub][parcel])

            # Compute PSD using full-length FFT (periodogram)
            # This matches MATLAB's approach: pw = abs(fft(...)).^2 / (TT/TR)
            fft_vals = fft(ts_data, n=nfft)
            psd = (np.abs(fft_vals[:nfft//2])**2) / (NT / TR)

            if psd_sub is None:
                freqs = freqs_full
                psd_sub = np.zeros((NSUB, NPARCELS, len(psd)))
                if use_gauss_smooth:
                    psd_sub_smooth = np.zeros((NSUB, NPARCELS, len(psd)))
            psd_sub[sub, parcel] = psd

            # Apply Gaussian smoothing if requested (matches MATLAB)
            if use_gauss_smooth:
                # Convert sigma from Hz to bins
                sigma_bins = gauss_sigma / df
                Pxx = gaussfilt(psd, sigma_bins)
                psd_sub_smooth[sub, parcel] = Pxx  # Store smoothed PSD
            else:
                Pxx = psd
            
            f = freqs
            
            # Limit to search band
            mask = (f >= fmin) & (f <= min(fmax, fs/2 - 1e-12))
            if np.sum(mask) == 0:
                idx = np.argmax(Pxx)
                freq_refined_sub[sub, parcel] = f[idx]
                continue
            
            ff = f[mask]
            P = Pxx[mask]
            idx_rel = np.argmax(P)
            idx = np.arange(len(f))[mask][idx_rel]
            
            # Parabolic interpolation for sub-bin precision
            # This is an improvement over MATLAB's discrete bin approach
            if 1 <= idx <= len(f)-2:
                y0, y1, y2 = Pxx[idx-1], Pxx[idx], Pxx[idx+1]
                denom = (y0 - 2*y1 + y2)
                delta = 0.0 if denom == 0 else 0.5 * (y0 - y2) / denom
                # Clamp delta to [-0.5, 0.5] to avoid overshooting
                delta = np.clip(delta, -0.5, 0.5)
                freq_refined = f[idx] + delta * (f[1]-f[0])
            else:
                freq_refined = f[idx]
            
            freq_refined_sub[sub, parcel] = freq_refined
    
    # Group-level PSD and peak frequency
    psd_group = psd_sub.mean(axis=0)

    # Apply Gaussian smoothing to group PSD if requested
    if use_gauss_smooth:
        sigma_bins = gauss_sigma / df
        psd_group_smooth = np.zeros_like(psd_group)
        for parcel in range(NPARCELS):
            psd_group_smooth[parcel] = gaussfilt(psd_group[parcel], sigma_bins)
        psd_group = psd_group_smooth
        # Use smoothed PSD for subjects as well
        psd_sub = psd_sub_smooth

    freq_refined_group = np.zeros(NPARCELS)
    for parcel in range(NPARCELS):
        Pmean = psd_group[parcel]
        mask = (freqs >= fmin) & (freqs <= min(fmax, fs/2 - 1e-12))
        if np.sum(mask) == 0:
            idx = np.argmax(Pmean)
            freq_refined_group[parcel] = freqs[idx]
            continue
        ff = freqs[mask]
        P = Pmean[mask]
        idx_rel = np.argmax(P)
        idx = np.arange(len(freqs))[mask][idx_rel]

        if 1 <= idx <= len(freqs)-2:
            y0, y1, y2 = Pmean[idx-1], Pmean[idx], Pmean[idx+1]
            denom = (y0 - 2*y1 + y2)
            delta = 0.0 if denom == 0 else 0.5 * (y0 - y2) / denom
            delta = np.clip(delta, -0.5, 0.5)
            freq_refined = freqs[idx] + delta * (freqs[1]-freqs[0])
        else:
            freq_refined = freqs[idx]

        freq_refined_group[parcel] = freq_refined

    return freq_refined_group, psd_group, freq_refined_sub, psd_sub, freqs


def psd_peak_freq_welch(ts, TR, nperseg=None, zero_pad=8, fmin=0.008, fmax=0.08):
    """
    Original Welch-based method from Compute_Hopf_Freq_HCP_Schaefer100_subs_v1.ipynb.
    
    Kept for comparison purposes. NOT recommended for fMRI peak frequency
    estimation due to reduced frequency resolution from segmentation.
    
    Parameters
    ----------
    ts : array, shape (NSUB, NPARCELS, NTIMEPOINTS)
        BOLD time series data.
    TR : float
        Sampling interval in seconds.
    nperseg : int or None
        Length of each Welch segment. If None, defaults to max(8, len/8).
    zero_pad : int
        Factor for zero-padding in FFT to refine frequency resolution.
    fmin, fmax : float
        Frequency search bounds in Hz.
    
    Returns
    -------
    freq_refined_group, psd_group, freq_refined_sub, psd_sub, freqs
    """
    x = x_to_3d(ts)
    NSUB, NPARCELS, NT = x.shape
    fs = 1.0 / TR
    
    if nperseg is None:
        nperseg = max(8, NT // 8)
    nfft = int(2 ** (int(np.ceil(np.log2(nperseg * zero_pad)))))
    
    # Allocate storage
    freq_refined_sub = np.zeros((NSUB, NPARCELS))
    psd_sub = None
    freqs = None
    
    # Loop over subjects and parcels
    for sub in range(NSUB):
        for parcel in range(NPARCELS):
            ts = x[sub, parcel] - np.mean(x[sub, parcel])
            f, Pxx = signal.welch(ts, fs=fs, nperseg=nperseg, nfft=nfft,
                                  detrend='constant', window='hann')
            if psd_sub is None:
                freqs = f
                psd_sub = np.zeros((NSUB, NPARCELS, len(f)))
            psd_sub[sub, parcel] = Pxx
            
            # Limit to search band
            mask = (f >= fmin) & (f <= min(fmax, fs/2 - 1e-12))
            if np.sum(mask) == 0:
                idx = np.argmax(Pxx)
                freq_refined_sub[sub, parcel] = f[idx]
                continue
            
            ff = f[mask]
            P = Pxx[mask]
            idx_rel = np.argmax(P)
            idx = np.arange(len(f))[mask][idx_rel]
            
            # Parabolic interpolation
            if 1 <= idx <= len(f)-2:
                y0, y1, y2 = Pxx[idx-1], Pxx[idx], Pxx[idx+1]
                denom = (y0 - 2*y1 + y2)
                delta = 0.0 if denom == 0 else 0.5 * (y0 - y2) / denom
                freq_refined = f[idx] + delta * (f[1]-f[0])
            else:
                freq_refined = f[idx]
            
            freq_refined_sub[sub, parcel] = freq_refined
    
    # Group-level PSD and peak frequency
    psd_group = psd_sub.mean(axis=0)
    freq_refined_group = np.zeros(NPARCELS)
    for parcel in range(NPARCELS):
        Pmean = psd_group[parcel]
        mask = (freqs >= fmin) & (freqs <= min(fmax, fs/2 - 1e-12))
        if np.sum(mask) == 0:
            idx = np.argmax(Pmean)
            freq_refined_group[parcel] = freqs[idx]
            continue
        ff = freqs[mask]
        P = Pmean[mask]
        idx_rel = np.argmax(P)
        idx = np.arange(len(freqs))[mask][idx_rel]
        
        if 1 <= idx <= len(freqs)-2:
            y0, y1, y2 = Pmean[idx-1], Pmean[idx], Pmean[idx+1]
            denom = (y0 - 2*y1 + y2)
            delta = 0.0 if denom == 0 else 0.5 * (y0 - y2) / denom
            freq_refined = freqs[idx] + delta * (freqs[1]-freqs[0])
        else:
            freq_refined = freqs[idx]
        
        freq_refined_group[parcel] = freq_refined
    
    return freq_refined_group, psd_group, freq_refined_sub, psd_sub, freqs

### WHWM ###################################################
def find_hwhm(freq, power, peak_freq):
    """Find half-width at half maximum around the given peak."""
    half_max = np.max(power) / 2
    # Indices for left and right of the peak
    peak_idx = np.argmin(np.abs(freq - peak_freq))

    # Left side crossing
    left_idx = np.where(power[:peak_idx] < half_max)[0]
    left_cross = freq[left_idx[-1]] if len(left_idx) > 0 else freq[0]

    # Right side crossing
    right_idx = np.where(power[peak_idx:] < half_max)[0]
    right_cross = freq[peak_idx + right_idx[0]] if len(right_idx) > 0 else freq[-1]

    hwhm = (right_cross - left_cross) / 2
    return left_cross, right_cross, hwhm


### Plotting Functions for Method Comparison ###################

def plot_freq_comparison(freq_group_welch, freq_group_hybrid, freq_group_gauss, 
                         parcel_labels=None, figsize=(14, 6)):
    """
    Plot group-level peak frequency comparison across all parcels.
    
    Parameters
    ----------
    freq_group_welch : ndarray, shape (NPARCELS,)
        Peak frequencies from Welch method.
    freq_group_hybrid : ndarray, shape (NPARCELS,)
        Peak frequencies from Hybrid method (no smoothing).
    freq_group_gauss : ndarray, shape (NPARCELS,)
        Peak frequencies from Hybrid + Gaussian smoothing method.
    parcel_labels : list, optional
        Labels for parcels. If None, uses numeric indices.
    figsize : tuple, optional
        Figure size (width, height).
    """
    import matplotlib.pyplot as plt
    
    NPARCELS = len(freq_group_welch)
    if parcel_labels is None:
        parcel_labels = [f'P{i+1}' for i in range(NPARCELS)]
    
    x = np.arange(NPARCELS)
    width = 0.25
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Bar plot comparison
    ax = axes[0]
    ax.bar(x - width, freq_group_welch, width, label='Welch', alpha=0.8)
    ax.bar(x, freq_group_hybrid, width, label='Hybrid (no smooth)', alpha=0.8)
    ax.bar(x + width, freq_group_gauss, width, label='Hybrid + Gauss', alpha=0.8)
    ax.axhline(y=np.mean(freq_group_welch), color='C0', linestyle='--', alpha=0.5)
    ax.axhline(y=np.mean(freq_group_hybrid), color='C1', linestyle='--', alpha=0.5)
    ax.axhline(y=np.mean(freq_group_gauss), color='C2', linestyle='--', alpha=0.5)
    ax.set_xlabel('Parcel')
    ax.set_ylabel('Peak Frequency (Hz)')
    ax.set_title('Peak Frequency by Parcel - All Methods')
    ax.set_xticks(x)
    ax.set_xticklabels(parcel_labels, rotation=90, fontsize=6)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # Scatter comparison
    ax = axes[1]
    ax.scatter(freq_group_welch, freq_group_hybrid, alpha=0.5, label='Hybrid vs Welch', s=30)
    ax.scatter(freq_group_welch, freq_group_gauss, alpha=0.5, label='Hybrid+Gauss vs Welch', s=30)
    ax.plot([0, 0.1], [0, 0.1], 'k--', alpha=0.5, label='Identity')
    ax.set_xlabel('Welch Peak Frequency (Hz)')
    ax.set_ylabel('Hybrid Peak Frequency (Hz)')
    ax.set_title('Method Comparison Scatter')
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    return fig, axes


def plot_psd_comparison(freqs_welch, psd_group_welch, freqs_hybrid, psd_group_hybrid,
                        parcel_indices=None, parcel_labels=None, fmin=0.005, fmax=0.15,
                        figsize=(14, 8)):
    """
    Plot group-level PSD comparison for selected parcels.
    
    Parameters
    ----------
    freqs_welch : ndarray
        Frequency vector for Welch method.
    psd_group_welch : ndarray, shape (NPARCELS, N_freqs)
        Group PSD for Welch method.
    freqs_hybrid : ndarray
        Frequency vector for Hybrid method.
    psd_group_hybrid : ndarray, shape (NPARCELS, N_freqs)
        Group PSD for Hybrid method.
    parcel_indices : list, optional
        Indices of parcels to plot. If None, plots first 6 parcels.
    parcel_labels : list, optional
        Labels for parcels.
    fmin, fmax : float, optional
        Frequency limits for plotting.
    figsize : tuple, optional
        Figure size (width, height).
    """
    import matplotlib.pyplot as plt
    
    if parcel_indices is None:
        parcel_indices = [0, 1, 2, 10, 20, 50]  # Default: some early and scattered parcels
    
    if parcel_labels is None:
        parcel_labels = [f'Parcel {i+1}' for i in parcel_indices]
    
    n_plots = len(parcel_indices)
    cols = 3
    rows = (n_plots + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = axes.flatten() if n_plots > 1 else [axes]
    
    for idx, (parcel_idx, ax) in enumerate(zip(parcel_indices, axes)):
        # Welch PSD
        ax.plot(freqs_welch, psd_group_welch[parcel_idx], 'b-', alpha=0.7, 
                label='Welch', linewidth=1.5)
        # Hybrid PSD
        ax.plot(freqs_hybrid, psd_group_hybrid[parcel_idx], 'r-', alpha=0.7, 
                label='Hybrid', linewidth=1.5)
        
        # Mark peaks
        mask = (freqs_welch >= fmin) & (freqs_welch <= fmax)
        if np.sum(mask) > 0:
            peak_idx = np.argmax(psd_group_welch[parcel_idx, mask])
            peak_freq = freqs_welch[mask][peak_idx]
            peak_val = psd_group_welch[parcel_idx, mask][peak_idx]
            ax.plot(peak_freq, peak_val, 'bo', markersize=8, label=f'Welch peak: {peak_freq:.3f} Hz')
        
        mask = (freqs_hybrid >= fmin) & (freqs_hybrid <= fmax)
        if np.sum(mask) > 0:
            peak_idx = np.argmax(psd_group_hybrid[parcel_idx, mask])
            peak_freq = freqs_hybrid[mask][peak_idx]
            peak_val = psd_group_hybrid[parcel_idx, mask][peak_idx]
            ax.plot(peak_freq, peak_val, 'ro', markersize=8, label=f'Hybrid peak: {peak_freq:.3f} Hz')
        
        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('Power Spectral Density')
        ax.set_title(f'{parcel_labels[idx]}')
        ax.set_xlim(fmin, fmax)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_plots, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    return fig, axes


def plot_subject_psd_comparison(freqs_welch, psd_sub_welch, freqs_hybrid, psd_sub_hybrid,
                                 freq_group_welch, freq_group_hybrid,
                                 subject_idx=0, parcel_indices=None,
                                 fmin=0.005, fmax=0.15, figsize=(14, 8)):
    """
    Plot subject-level PSD comparison for selected parcels.
    
    Parameters
    ----------
    freqs_welch : ndarray
        Frequency vector for Welch method.
    psd_sub_welch : ndarray, shape (NSUB, NPARCELS, N_freqs)
        Subject PSD for Welch method.
    freqs_hybrid : ndarray
        Frequency vector for Hybrid method.
    psd_sub_hybrid : ndarray, shape (NSUB, NPARCELS, N_freqs)
        Subject PSD for Hybrid method.
    subject_idx : int, optional
        Index of subject to plot.
    parcel_indices : list, optional
        Indices of parcels to plot. If None, plots first 6 parcels.
    fmin, fmax : float, optional
        Frequency limits for plotting.
    figsize : tuple, optional
        Figure size (width, height).
    """
    import matplotlib.pyplot as plt
    
    if parcel_indices is None:
        parcel_indices = [0, 1, 2, 10, 20, 50]
    
    parcel_labels = [f'Parcel {i+1}' for i in parcel_indices]
    
    n_plots = len(parcel_indices)
    cols = 3
    rows = (n_plots + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = axes.flatten() if n_plots > 1 else [axes]
    
    for idx, (parcel_idx, ax) in enumerate(zip(parcel_indices, axes)):
        # Welch PSD
        ax.plot(freqs_welch, psd_sub_welch[subject_idx, parcel_idx], 'b-', alpha=0.7,
                label='Welch', linewidth=1.5)
        # Hybrid PSD
        ax.plot(freqs_hybrid, psd_sub_hybrid[subject_idx, parcel_idx], 'r-', alpha=0.7,
                label='Hybrid', linewidth=1.5)
        
        # Mark peaks
        mask = (freqs_welch >= fmin) & (freqs_welch <= fmax)
        if np.sum(mask) > 0:
            peak_idx = np.argmax(psd_sub_welch[subject_idx, parcel_idx, mask])
            peak_freq = freqs_welch[mask][peak_idx]
            peak_val = psd_sub_welch[subject_idx, parcel_idx, mask][peak_idx]
            ax.plot(peak_freq, peak_val, 'bo', markersize=8)
        
        mask = (freqs_hybrid >= fmin) & (freqs_hybrid <= fmax)
        if np.sum(mask) > 0:
            peak_idx = np.argmax(psd_sub_hybrid[subject_idx, parcel_idx, mask])
            peak_freq = freqs_hybrid[mask][peak_idx]
            peak_val = psd_sub_hybrid[subject_idx, parcel_idx, mask][peak_idx]
            ax.plot(peak_freq, peak_val, 'ro', markersize=8)
        
        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('Power Spectral Density')
        ax.set_title(f'{parcel_labels[idx]} (Subj {subject_idx+1})')
        ax.set_xlim(fmin, fmax)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_plots, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    return fig, axes


def plot_all_comparison(freq_group_welch, psd_group_welch, freqs_welch,
                        freq_group_hybrid, psd_group_hybrid, freqs_hybrid,
                        freq_group_gauss, psd_group_gauss, freqs_gauss,
                        freq_sub_welch, psd_sub_welch,
                        freq_sub_hybrid, psd_sub_hybrid,
                        parcel_indices=None, subject_idx=0,
                        fmin=0.005, fmax=0.15, figsize=(16, 12)):
    """
    Comprehensive comparison plot: group frequencies, group PSD, and subject PSD.
    
    Parameters
    ----------
    All parameters correspond to outputs from psd_peak_freq_welch and psd_peak_freq_hybrid.
    parcel_indices : list, optional
        Indices of parcels to plot. If None, uses [0, 1, 2, 10, 20, 50].
    subject_idx : int, optional
        Subject index for subject-level plots.
    fmin, fmax : float, optional
        Frequency limits for PSD plots.
    figsize : tuple, optional
        Figure size (width, height).
    """
    import matplotlib.pyplot as plt
    
    if parcel_indices is None:
        parcel_indices = [0, 1, 2, 10, 20, 50]
    
    parcel_labels = [f'P{i+1}' for i in parcel_indices]
    NPARCELS = len(freq_group_welch)
    
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
    
    # ========== TOP ROW: Group Frequencies ==========
    # (1,1) Bar plot
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(NPARCELS)
    width = 0.25
    ax1.bar(x - width, freq_group_welch, width, label='Welch', alpha=0.7, color='C0')
    ax1.bar(x, freq_group_hybrid, width, label='Hybrid', alpha=0.7, color='C1')
    ax1.bar(x + width, freq_group_gauss, width, label='Hybrid+Gauss', alpha=0.7, color='C2')
    ax1.axhline(y=np.mean(freq_group_welch), color='C0', linestyle='--', alpha=0.5, 
                label=f'Welch mean: {np.mean(freq_group_welch):.3f} Hz')
    ax1.axhline(y=np.mean(freq_group_hybrid), color='C1', linestyle='--', alpha=0.5,
                label=f'Hybrid mean: {np.mean(freq_group_hybrid):.3f} Hz')
    ax1.axhline(y=np.mean(freq_group_gauss), color='C2', linestyle='--', alpha=0.5,
                label=f'Hybrid+Gauss mean: {np.mean(freq_group_gauss):.3f} Hz')
    ax1.set_xlabel('Parcel')
    ax1.set_ylabel('Peak Frequency (Hz)')
    ax1.set_title('Group Peak Frequencies\n(All Parcels)')
    ax1.set_xticks(x[::10])
    ax1.set_xticklabels([f'P{i+1}' for i in range(0, NPARCELS, 10)], fontsize=6)
    ax1.legend(fontsize=7)
    ax1.grid(axis='y', alpha=0.3)
    
    # (1,2) Scatter: Welch vs Hybrid
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.scatter(freq_group_welch, freq_group_hybrid, alpha=0.5, s=20, color='C1')
    ax2.plot([0, 0.1], [0, 0.1], 'k--', alpha=0.5, label='Identity')
    ax2.set_xlabel('Welch (Hz)')
    ax2.set_ylabel('Hybrid (Hz)')
    ax2.set_title('Welch vs Hybrid\nGroup Frequencies')
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    
    # (1,3) Scatter: Welch vs Hybrid+Gauss
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.scatter(freq_group_welch, freq_group_gauss, alpha=0.5, s=20, color='C2')
    ax3.plot([0, 0.1], [0, 0.1], 'k--', alpha=0.5, label='Identity')
    ax3.set_xlabel('Welch (Hz)')
    ax3.set_ylabel('Hybrid + Gauss (Hz)')
    ax3.set_title('Welch vs Hybrid+Gauss\nGroup Frequencies')
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.3)
    
    # ========== MIDDLE ROW: Group PSD ==========
    for idx, (parcel_idx, col) in enumerate(zip(parcel_indices, range(3))):
        ax = fig.add_subplot(gs[1, col])
        
        # Welch
        ax.plot(freqs_welch, psd_group_welch[parcel_idx], 'b-', alpha=0.7, 
                label='Welch', linewidth=1.5)
        # Hybrid
        ax.plot(freqs_hybrid, psd_group_hybrid[parcel_idx], 'r-', alpha=0.7, 
                label='Hybrid', linewidth=1.5)
        # Hybrid + Gauss
        ax.plot(freqs_gauss, psd_group_gauss[parcel_idx], 'g-', alpha=0.7, 
                label='Hybrid+Gauss', linewidth=1.5)
        
        # Mark peaks
        for freqs, psd, color, marker in [(freqs_welch, psd_group_welch[parcel_idx], 'b', 'o'),
                                           (freqs_hybrid, psd_group_hybrid[parcel_idx], 'r', 's'),
                                           (freqs_gauss, psd_group_gauss[parcel_idx], 'g', '^')]:
            mask = (freqs >= fmin) & (freqs <= fmax)
            if np.sum(mask) > 0:
                peak_idx = np.argmax(psd[mask])
                ax.plot(freqs[mask][peak_idx], psd[mask][peak_idx], 
                       f'{color}{marker}', markersize=8, alpha=0.8)
        
        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('PSD')
        ax.set_title(f'Group PSD - {parcel_labels[idx]}')
        ax.set_xlim(fmin, fmax)
        ax.legend(fontsize=6)
        ax.grid(alpha=0.3)
    
    # ========== BOTTOM ROW: Subject PSD ==========
    for idx, (parcel_idx, col) in enumerate(zip(parcel_indices, range(3))):
        ax = fig.add_subplot(gs[2, col])
        
        # Welch
        ax.plot(freqs_welch, psd_sub_welch[subject_idx, parcel_idx], 'b-', alpha=0.7, 
                label='Welch', linewidth=1.5)
        # Hybrid
        ax.plot(freqs_hybrid, psd_sub_hybrid[subject_idx, parcel_idx], 'r-', alpha=0.7, 
                label='Hybrid', linewidth=1.5)
        
        # Mark peaks
        for freqs, psd, color in [(freqs_welch, psd_sub_welch[subject_idx, parcel_idx], 'b'),
                                   (freqs_hybrid, psd_sub_hybrid[subject_idx, parcel_idx], 'r')]:
            mask = (freqs >= fmin) & (freqs <= fmax)
            if np.sum(mask) > 0:
                peak_idx = np.argmax(psd[mask])
                ax.plot(freqs[mask][peak_idx], psd[mask][peak_idx], 
                       f'{color}o', markersize=8, alpha=0.8)
        
        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('PSD')
        ax.set_title(f'Subject {subject_idx+1} PSD - {parcel_labels[idx]}')
        ax.set_xlim(fmin, fmax)
        ax.legend(fontsize=6)
        ax.grid(alpha=0.3)
    
    # Add super titles
    fig.suptitle('PSD Peak Frequency Method Comparison', fontsize=14, fontweight='bold', y=0.98)
    
    return fig
