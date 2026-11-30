"""Hand-crafted spectral features for the LR / SVM baselines.

Per epoch and channel (Welch PSD, 2-s Hann window, 50 % overlap -> 0.5 Hz resolution):
  log10 band power  theta 4-8 Hz, alpha 8-13 Hz, beta 13-30 Hz      (3 x n_channels)
  log10 theta/alpha and log10 (theta+alpha)/beta                      (2 x n_channels)
With 58 channels this gives 290 features (order: all channels of feature 1, then feature 2 ...).
The log makes the skewed power/ratio distributions closer to Gaussian for the linear model;
it is a monotonic transform, so the ratios carry the same information.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

FEATURE_NAMES = ["theta", "alpha", "beta", "theta/alpha", "(theta+alpha)/beta"]


def band_powers(X: np.ndarray, sfreq: float, bands: dict, win_s: float, overlap: float):
    """X: (n_epochs, n_channels, n_samples) in uV -> dict band -> (n_epochs, n_channels)."""
    nper = int(win_s * sfreq)
    f, P = welch(X, fs=sfreq, nperseg=nper, noverlap=int(nper * overlap), axis=-1)
    df = f[1] - f[0]
    return {b: P[..., (f >= lo) & (f < hi)].sum(-1) * df for b, (lo, hi) in bands.items()}


def extract(X: np.ndarray, sfreq: float, cfg_feat: dict) -> np.ndarray:
    bp = band_powers(X, sfreq, cfg_feat["bands"], cfg_feat["welch_win_s"], cfg_feat["welch_overlap"])
    eps = 1e-12
    th, al, be = bp["theta"], bp["alpha"], bp["beta"]
    feats = [np.log10(th + eps), np.log10(al + eps), np.log10(be + eps),
             np.log10((th + eps) / (al + eps)), np.log10((th + al + eps) / (be + eps))]
    return np.concatenate(feats, axis=1).astype(np.float32)


def feature_labels(ch_names) -> list[str]:
    return [f"{n}@{c}" for n in FEATURE_NAMES for c in ch_names]
