"""
Per-cycle features of the classical-ML baseline of Slapničar et al. 2019
(Sensors 19, 3420), §2.1–2.2 and Table 1.

Pre-processing (paper §2.1): z-score → 4th-order Butterworth band-pass 0.5–8 Hz →
Hampel filter (7-sample window, 3 σ) → cycle segmentation with the Elgendi et
al. two-moving-average peak detector.  (Zero-phase filtering is used.)

Table 1 features (28 per cycle):
  temporal : Tc, Ts, Td, Tsteepest, TdiaNotch, TSysToDiaNotch, TdiaToEnd,
             Ratio (systolic / diastolic-notch amplitude, above the cycle foot)
  frequency: three largest Welch-PSD peaks (magnitude + frequency, 6 values),
             energy (Σ|FFT|² / N), entropy of the normalised FFT magnitudes,
             binned distribution of FFT magnitudes in 10 equal bins 0–62.5 Hz
  shape    : skewness, kurtosis of the cycle
TdiaNotch = time of the second peak of PPG'; when PPG' has no second peak (the
common case, as the paper notes) the point where PPG' is closest to zero
between the systolic peak and the cycle end is used — exactly the paper's rule.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import find_peaks, welch
from scipy.stats import kurtosis, skew

from related_works.common.ppg import butter_bandpass, elgendi_peaks, hampel, zscore

FEATURE_NAMES = (["Tc", "Ts", "Td", "Tsteepest", "TdiaNotch", "TSysToDiaNotch", "TdiaToEnd", "Ratio",
                  "psd_mag1", "psd_freq1", "psd_mag2", "psd_freq2", "psd_mag3", "psd_freq3",
                  "energy", "entropy"] + [f"bin{i}" for i in range(10)] + ["skewness", "kurtosis"])


def cycle_features(c, fs):
    n = len(c)
    sys = int(np.argmax(c))
    d1 = np.gradient(c) * fs
    steep = int(np.argmax(d1[:sys + 1]))
    pk, _ = find_peaks(d1)
    later = pk[pk > sys]
    if len(later):
        notch = int(later[0])
    else:
        notch = sys + 1 + int(np.argmin(np.abs(d1[sys + 1:n - 1]))) if n - 1 > sys + 1 else sys
    base = c[0]
    ratio = (c[sys] - base) / (c[notch] - base) if c[notch] - base != 0 else np.nan

    nper = min(n, 64)
    f, p = welch(c - c.mean(), fs=fs, nperseg=nper, nfft=max(256, nper))
    pp, _ = find_peaks(p)
    top = pp[np.argsort(p[pp])[::-1][:3]] if len(pp) else np.array([], int)
    psd = []
    for k in range(3):
        psd += [p[top[k]], f[top[k]]] if k < len(top) else [np.nan, np.nan]

    X = np.abs(np.fft.rfft(c))
    energy = np.sum(X ** 2) / n
    q = X / X.sum() if X.sum() > 0 else X
    q = q[q > 0]
    entropy = -np.sum(q * np.log(q))
    fr = np.fft.rfftfreq(n, 1 / fs)
    bins = np.histogram(fr, bins=10, range=(0, fs / 2), weights=X)[0]
    bins = bins / bins.sum() if bins.sum() > 0 else bins

    t = lambda i: i / fs   # noqa: E731
    return [t(n - 1), t(sys), t(n - 1 - sys), t(steep), t(notch), t(notch - sys), t(n - 1 - notch), ratio,
            *psd, energy, entropy, *bins, skew(c), kurtosis(c)]


def segment_cycles(raw, fs):
    x = hampel(butter_bandpass(zscore(raw), fs, 0.5, 8.0, order=4))
    onsets, _ = elgendi_peaks(x, fs)
    out = []
    for a, b in zip(onsets[:-1], onsets[1:]):
        if b - a >= int(0.25 * fs):
            out.append(cycle_features(x[a:b + 1], fs))
    return out


def extract(ppg, fs, n_jobs=-1):
    """Returns (features DataFrame with one row per cycle, segment index per row)."""
    per = Parallel(n_jobs=n_jobs, batch_size=128)(delayed(segment_cycles)(x, fs) for x in ppg)
    rows, seg = [], []
    for i, cyc in enumerate(per):
        rows += cyc
        seg += [i] * len(cyc)
    df = pd.DataFrame(rows, columns=FEATURE_NAMES)
    df.insert(0, "segment", seg)
    return df
