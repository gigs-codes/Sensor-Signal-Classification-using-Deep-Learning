"""
utils/preprocessing.py - Signal preprocessing and feature extraction
"""

import numpy as np
from scipy import signal as sp_signal
from scipy.stats import skew, kurtosis
from typing import Optional


# ──────────────────────────────────────────────
#  Core preprocessing pipeline
# ──────────────────────────────────────────────

def preprocess_signals(
    data: np.ndarray,
    fs: float = 50.0,
    lowcut: Optional[float] = 0.5,
    highcut: Optional[float] = 20.0,
    normalize: bool = True,
    remove_dc: bool = True,
) -> np.ndarray:
    """
    Full preprocessing pipeline for raw sensor signals.

    Args:
        data:      (T, C) array of raw samples.
        fs:        Sampling frequency in Hz.
        lowcut:    High-pass cut-off (Hz). None = skip.
        highcut:   Low-pass cut-off (Hz). None = skip.
        normalize: Z-score per channel if True.
        remove_dc: Subtract channel mean (DC offset removal).

    Returns:
        Cleaned (T, C) float32 array.
    """
    data = data.copy().astype(np.float32)

    if remove_dc:
        data -= data.mean(axis=0, keepdims=True)

    if lowcut is not None or highcut is not None:
        data = bandpass_filter(data, fs, lowcut, highcut)

    if normalize:
        data = z_score_normalize(data)

    return data


def bandpass_filter(
    data: np.ndarray,
    fs: float,
    lowcut: Optional[float],
    highcut: Optional[float],
    order: int = 4,
) -> np.ndarray:
    """Apply a Butterworth bandpass / highpass / lowpass filter."""
    nyq = fs / 2.0
    if lowcut and highcut:
        Wn = [lowcut / nyq, highcut / nyq]
        btype = "band"
    elif lowcut:
        Wn = lowcut / nyq
        btype = "high"
    else:
        Wn = highcut / nyq
        btype = "low"

    b, a = sp_signal.butter(order, Wn, btype=btype)
    return sp_signal.filtfilt(b, a, data, axis=0).astype(np.float32)


def z_score_normalize(data: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Z-score normalisation per channel."""
    mu  = data.mean(axis=0, keepdims=True)
    std = data.std(axis=0,  keepdims=True) + eps
    return ((data - mu) / std).astype(np.float32)


def min_max_normalize(data: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Min-max scaling to [0, 1] per channel."""
    lo  = data.min(axis=0, keepdims=True)
    hi  = data.max(axis=0, keepdims=True)
    return ((data - lo) / (hi - lo + eps)).astype(np.float32)


# ──────────────────────────────────────────────
#  Feature extraction (for classical baselines)
# ──────────────────────────────────────────────

def extract_time_domain_features(window: np.ndarray) -> np.ndarray:
    """
    Extract hand-crafted time-domain features from a signal window.

    Args:
        window: (W, C) array.

    Returns:
        1-D feature vector of length C * 8.
    """
    feats = []
    for ch in range(window.shape[1]):
        x = window[:, ch]
        feats.extend([
            x.mean(),
            x.std(),
            x.min(),
            x.max(),
            x.max() - x.min(),          # peak-to-peak
            np.sqrt(np.mean(x ** 2)),   # RMS
            skew(x),
            kurtosis(x),
        ])
    return np.array(feats, dtype=np.float32)


def extract_frequency_features(window: np.ndarray, fs: float = 50.0) -> np.ndarray:
    """
    Extract PSD-based spectral features.

    Returns:
        1-D feature vector with mean frequency, spectral entropy, and band powers.
    """
    freqs, psd = sp_signal.periodogram(window, fs=fs, axis=0)
    feats = []
    bands = [(0, 2), (2, 5), (5, 10), (10, 20)]  # Hz bands
    for ch in range(window.shape[1]):
        p = psd[:, ch]
        total = p.sum() + 1e-12
        # Spectral entropy
        p_norm = p / total
        entropy = -np.sum(p_norm * np.log(p_norm + 1e-12))
        # Mean frequency
        mean_freq = (freqs * p).sum() / total
        feats.extend([mean_freq, entropy])
        for lo, hi in bands:
            mask = (freqs >= lo) & (freqs < hi)
            feats.append(p[mask].sum() / total)
    return np.array(feats, dtype=np.float32)


def extract_all_features(window: np.ndarray, fs: float = 50.0) -> np.ndarray:
    """Combine time-domain and frequency features into a single vector."""
    return np.concatenate([
        extract_time_domain_features(window),
        extract_frequency_features(window, fs)
    ])


# ──────────────────────────────────────────────
#  Sliding window helper
# ──────────────────────────────────────────────

def sliding_windows(
    signal: np.ndarray,
    window: int = 128,
    step: int = 64,
) -> np.ndarray:
    """
    Segment a (T, C) signal into (N, window, C) windows using stride tricks.
    No data is copied — returns a read-only view.
    """
    T, C = signal.shape
    n_windows = (T - window) // step + 1
    shape   = (n_windows, window, C)
    strides = (signal.strides[0] * step, signal.strides[0], signal.strides[1])
    return np.lib.stride_tricks.as_strided(signal, shape=shape, strides=strides)
