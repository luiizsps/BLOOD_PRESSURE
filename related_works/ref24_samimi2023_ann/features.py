"""
Cardiovascular-dynamics (inter-beat-interval, IBI) features of Samimi & Dajani 2023.

Final model (paper §3.3) uses 7 IBI features: SDNN, PRVTi, TINN, LF, HF, α1, α2.
IBIs of the PPG PEAKS feed the SBP estimator and IBIs of the TROUGHS feed the
DBP estimator (paper §2.2, Fig. 2).

Adaptation to 10-s PulseDB segments (the paper used 8–10-MINUTE recordings):
  * a 10-s segment holds only ~6–25 IBIs, so several HRV features are poorly
    defined; they are still computed with the standard definitions:
      - LF (0.04–0.15 Hz) / HF (0.15–0.40 Hz): Lomb–Scargle power of the IBI
        series (unevenly sampled, so no resampling is needed);
      - α1: DFA slope over box sizes n = 4 … min(16, N//2) (requires ≥ 8 IBIs);
      - α2 (n = 16 … 64 beats) cannot be computed from ≤ 26 beats → omitted.
  * the 7 morphology features (mPTP: cardiac period, diastolic time, diastolic
    width at 25/75 %, sum of widths at 33/75 %, width ratio at 10 %) are the
    PRE-COMPUTED morph_features of the CNN-COIN pipeline — the CNN-COIN paper
    took this exact feature set from Samimi 2023, so both models see identical
    morphology inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import lombscargle

from related_works.common.ppg import detect_beats

IBI_FEATURES = ["SDNN", "PRVTi", "TINN", "LF", "HF", "alpha1"]
HIST_BIN_S = 1.0 / 128.0          # standard HRV histogram bin width (7.8125 ms)


def _tinn(ibi_ms):
    """Triangular interpolation of the IBI histogram (Task Force 1996):
    baseline width M − N of the triangle that best fits the histogram."""
    bw = HIST_BIN_S * 1000
    edges = np.arange(ibi_ms.min() - bw, ibi_ms.max() + 2 * bw, bw)
    D, _ = np.histogram(ibi_ms, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2
    X = int(np.argmax(D))
    best, best_err = (0, len(D) - 1), np.inf
    for n in range(0, X + 1):
        for m in range(X, len(D)):
            q = np.zeros(len(D))
            if X > n:
                q[n:X + 1] = np.linspace(0, D[X], X - n + 1)
            if m > X:
                q[X:m + 1] = np.linspace(D[X], 0, m - X + 1)
            q[X] = D[X]
            err = np.sum((D - q) ** 2)
            if err < best_err:
                best, best_err = (n, m), err
    return centers[best[1]] - centers[best[0]]


def _dfa_alpha1(ibi):
    N = len(ibi)
    nmax = min(16, N // 2)
    if nmax < 4:
        return np.nan
    y = np.cumsum(ibi - ibi.mean())
    scales, F = [], []
    for n in range(4, nmax + 1):
        k = N // n
        rms = []
        for b in range(k):
            seg = y[b * n:(b + 1) * n]
            t = np.arange(n)
            rms.append(np.mean((seg - np.polyval(np.polyfit(t, seg, 1), t)) ** 2))
        F.append(np.sqrt(np.mean(rms)))
        scales.append(n)
    F = np.asarray(F)
    if len(scales) < 2 or np.any(F <= 0):
        return np.nan
    return float(np.polyfit(np.log(scales), np.log(F), 1)[0])


def _band_power(t, ibi, lo, hi):
    if len(ibi) < 4:
        return np.nan
    f = np.linspace(lo, hi, 50)
    p = lombscargle(t, ibi - ibi.mean(), 2 * np.pi * f, normalize=False)
    # scale to ms²/Hz-like units consistent across segments, integrate over band
    return float(np.trapz(p * 2.0 / len(ibi), f))


def ibi_features(times_s):
    """Features of one IBI series defined by fiducial times (s)."""
    if len(times_s) < 4:
        return [np.nan] * len(IBI_FEATURES)
    ibi = np.diff(times_s) * 1000.0               # ms
    t = times_s[1:]
    sdnn = float(np.std(ibi, ddof=1))
    D, _ = np.histogram(ibi, bins=np.arange(ibi.min(), ibi.max() + HIST_BIN_S * 1000 * 1.0001,
                                            HIST_BIN_S * 1000))
    prvti = float(len(ibi) / D.max()) if D.size and D.max() > 0 else 1.0
    return [sdnn, prvti, _tinn(ibi), _band_power(t, ibi, 0.04, 0.15),
            _band_power(t, ibi, 0.15, 0.40), _dfa_alpha1(ibi)]


def _one(x, fs):
    onsets, peaks = detect_beats(x, fs)
    return ibi_features(peaks / fs) + ibi_features(onsets / fs) + [len(peaks)]


def extract(ppg: np.ndarray, fs: float, n_jobs: int = -1) -> pd.DataFrame:
    rows = Parallel(n_jobs=n_jobs, batch_size=256)(delayed(_one)(x, fs) for x in ppg)
    cols = [f"peak_{c}" for c in IBI_FEATURES] + [f"trough_{c}" for c in IBI_FEATURES] + ["n_beats"]
    return pd.DataFrame(rows, columns=cols)
