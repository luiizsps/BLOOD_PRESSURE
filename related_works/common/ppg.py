"""
Shared PPG signal-processing helpers (filters, beat segmentation, fiducial points).

Every replicated paper uses its own pre-processing and feature definitions (see each
ref*/features.py); this module only provides the building blocks.  Where a paper
describes its own fiducial-point algorithm concretely, that paper's module
implements it; otherwise the generic detectors below are used (and the README of
that paper says so).

Notation for one cycle (onset → next onset):
    sys    systolic peak            (x in Nishan / Chowdhury)
    notch  dicrotic notch           (z)
    dia    diastolic peak           (y)
    d1, d2 first / second derivative (VPG / APG)
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, firwin, lfilter, sosfiltfilt

# ─────────────────────────────────────────────────────────────────────────────
#  Filters / normalisation
# ─────────────────────────────────────────────────────────────────────────────


def minmax(x: np.ndarray) -> np.ndarray:
    r = x.max() - x.min()
    return (x - x.min()) / r if r > 0 else np.zeros_like(x)


def zscore(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / s if s > 0 else np.zeros_like(x)


def butter_lowpass(x, fs, fc, order, zero_phase=True):
    sos = butter(order, fc, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, x) if zero_phase else _sosfilt(sos, x)


def butter_bandpass(x, fs, lo, hi, order, zero_phase=True):
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x) if zero_phase else _sosfilt(sos, x)


def _sosfilt(sos, x):
    from scipy.signal import sosfilt
    return sosfilt(sos, x)


def fir_lowpass(x, fs, fc, order, zero_phase=False):
    """Linear-phase FIR low-pass with `order` (numtaps = order + 1).  With
    zero_phase=False the group delay (order/2 samples) is compensated by shifting."""
    taps = firwin(order + 1, fc, fs=fs)
    if zero_phase:
        return filtfilt(taps, [1.0], x, padlen=min(3 * len(taps), len(x) - 1))
    y = lfilter(taps, [1.0], np.concatenate([x, np.full(order // 2, x[-1])]))
    return y[order // 2:]


def hampel(x, half_window=3, n_sigmas=3.0):
    """Hampel outlier filter: window of 2*half_window+1 samples (7 by default),
    samples further than n_sigmas·1.4826·MAD from the window median are replaced
    by the median."""
    from numpy.lib.stride_tricks import sliding_window_view
    xp = np.pad(x, half_window, mode="edge")
    w = sliding_window_view(xp, 2 * half_window + 1)
    med = np.median(w, axis=1)
    mad = 1.4826 * np.median(np.abs(w - med[:, None]), axis=1)
    y = x.copy()
    bad = np.abs(x - med) > n_sigmas * mad
    y[bad] = med[bad]
    return y


def detrend_poly(x, deg=3):
    t = np.linspace(-1, 1, len(x))
    return x - np.polyval(np.polyfit(t, x, deg), t)


def derivatives(x, fs):
    d1 = np.gradient(x) * fs
    d2 = np.gradient(d1) * fs
    return d1, d2


# ─────────────────────────────────────────────────────────────────────────────
#  Beat segmentation
# ─────────────────────────────────────────────────────────────────────────────


def detect_beats(x, fs, min_rr_s=0.33, prom_frac=0.15):
    """Systolic peaks + onsets (feet).  Onset k = minimum between peak k-1 and
    peak k.  Returns (onsets, peaks) where cycle k spans onsets[k] → onsets[k+1]
    and contains peaks[k]."""
    rng = np.ptp(x)
    if rng <= 0:
        return np.array([], int), np.array([], int)
    pk, _ = find_peaks(x, distance=max(1, int(min_rr_s * fs)), prominence=prom_frac * rng)
    if len(pk) < 2:
        return np.array([], int), np.array([], int)
    onsets = [pk[j] + int(np.argmin(x[pk[j]:pk[j + 1]])) for j in range(len(pk) - 1)]
    # cycles: onset_k → onset_{k+1} containing peak_{k+1}
    onsets = np.asarray(onsets, int)
    peaks = pk[1:-1]
    if len(onsets) < 2:
        return np.array([], int), np.array([], int)
    return onsets, peaks


def cycles_from_onsets(onsets):
    return [(int(a), int(b)) for a, b in zip(onsets[:-1], onsets[1:])]


def elgendi_peaks(x, fs, w1_s=0.111, w2_s=0.667, beta=0.02):
    """Elgendi et al. (2013) two-moving-average systolic peak detector (used by
    Slapničar 2019).  Returns (onsets, peaks) in the same convention as detect_beats."""
    y = np.clip(x, 0, None) ** 2
    w1, w2 = max(1, int(round(w1_s * fs))), max(1, int(round(w2_s * fs)))
    ma_peak = np.convolve(y, np.ones(w1) / w1, mode="same")
    ma_beat = np.convolve(y, np.ones(w2) / w2, mode="same")
    thr = ma_beat + beta * y.mean()
    blocks = ma_peak > thr
    peaks = []
    i, n = 0, len(x)
    while i < n:
        if blocks[i]:
            j = i
            while j < n and blocks[j]:
                j += 1
            if j - i >= w1:
                peaks.append(i + int(np.argmax(x[i:j])))
            i = j
        else:
            i += 1
    pk = np.asarray(peaks, int)
    if len(pk) < 3:
        return np.array([], int), np.array([], int)
    onsets = np.asarray([pk[j] + int(np.argmin(x[pk[j]:pk[j + 1]])) for j in range(len(pk) - 1)], int)
    return onsets, pk[1:-1]


# ─────────────────────────────────────────────────────────────────────────────
#  Fiducial points inside one cycle
# ─────────────────────────────────────────────────────────────────────────────


def notch_dia_generic(c, d1, d2, sys):
    """Dicrotic notch and diastolic peak of a single cycle `c` (onset = 0).

    1. If the waveform has a secondary local maximum after the systolic peak
       (visible diastolic peak), dia = that maximum and notch = minimum between
       sys and dia  → method 'extrema'.
    2. Otherwise (≈ 60 % of PulseDB/VitalDB cycles): notch = first local maximum
       of the APG (d2) after the systolic peak (the APG e-wave, the standard
       notch surrogate), dia = first point after the notch where |d1| is minimal
       (the least-steep point of the diastolic shoulder) → method 'derivative'.
    Returns (notch, dia, method)."""
    n = len(c)
    seg = c[sys + 1:]
    if len(seg) > 3:
        mx, _ = find_peaks(seg, prominence=0.01 * np.ptp(c))
        if len(mx):
            dia = sys + 1 + int(mx[0])
            notch = sys + int(np.argmin(c[sys:dia + 1]))
            if sys < notch < dia:
                return notch, dia, "extrema"
    lo, hi = sys + 2, n - 2
    if hi - lo < 3:
        return None, None, "fail"
    e, _ = find_peaks(d2[lo:hi])
    notch = lo + int(e[0]) if len(e) else lo + int(np.argmax(d2[lo:hi]))
    if notch >= n - 3:
        return None, None, "fail"
    dia = notch + 1 + int(np.argmin(np.abs(d1[notch + 1:n - 1])))
    return notch, dia, "derivative"


def width_at(c, sys, frac):
    """Systolic and diastolic widths of cycle `c` at `frac` of the pulse height
    (onset-to-peak amplitude), by linear interpolation of the crossing times.
    Returns (systolic_width, diastolic_width) in samples or (nan, nan)."""
    base = c[0]
    lvl = base + frac * (c[sys] - base)
    up = np.flatnonzero((c[:sys] < lvl) & (c[1:sys + 1] >= lvl))
    dn = np.flatnonzero((c[sys:-1] >= lvl) & (c[sys + 1:] < lvl))
    if not len(up) or not len(dn):
        return np.nan, np.nan
    i = up[-1]
    t_up = i + (lvl - c[i]) / (c[i + 1] - c[i])
    j = sys + dn[0]
    t_dn = j + (c[j] - lvl) / (c[j] - c[j + 1])
    return sys - t_up, t_dn - sys


def safe_div(a, b):
    try:
        return float(a) / float(b) if b not in (0, 0.0) and np.isfinite(b) else np.nan
    except (TypeError, ZeroDivisionError):
        return np.nan
