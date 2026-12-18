"""
Feature extraction of M. H. Chowdhury et al. 2020 (Sensors 20, 3127), Tables 2–8:
107 features = 24 time-domain + 17 width + 16 derivative + 18 demographic-time
+ 16 frequency-domain + 10 statistical + 6 demographic.

Pre-processing (paper §2.2): z-score normalisation → 6th-order zero-phase
Butterworth low-pass, 25 Hz → baseline correction by subtracting a polynomial
trend (degree not reported; 3 is used).

Fiducial points (paper §2.3):
  foot   cycle onset (minimum between consecutive systolic peaks; the paper's
         APG zone-of-interest method targets the same point)
  notch  the paper's algorithm: draw a line from the systolic to the diastolic
         peak, subtract it from the signal, take the minimum, then refine it to
         the local minimum within a 50-ms window ("fix index")
  dia    diastolic peak: visible secondary maximum, or the derivative-based
         fallback of common.ppg.notch_dia_generic when absent
  a1/b1  first max / first min (after a1) of PPG'
  a2/b2  first max of PPG'' after a1 / first min of PPG'' after a2 (Table 4)
Per-cycle features are computed for every detected cycle and the MEDIAN over the
cycles of the 10-s segment is used (the paper's 2.1-s records hold ~2 cycles and
it does not state how they were combined).

Spectrum / statistics: computed over the whole pre-processed segment; the FFT
length equals the number of samples (as in the paper: 2100 for 2.1 s at 1 kHz).

Heart rate (feature 107) is computed from the PPG (60 / median peak-to-peak
interval) because PulseDB has no separate HR annotation.

"Features from the literature" (paper §2.3) = features 1–24 and 42–58.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.stats import kurtosis, skew

from related_works.common.ppg import (derivatives, detect_beats, detrend_poly, notch_dia_generic,
                                      safe_div, width_at, zscore)

T24 = ["x", "y", "z", "t1", "t2", "t3", "dT", "tpi", "tpp", "pulse_width", "IPA_A1/A2", "AI_y/x",
       "altAI_(x-y)/x", "t1/x", "y/(tpi-t3)", "t1/tpp", "t2/tpp", "t3/tpp", "dT/tpp", "z/x", "t2/z",
       "t3/y", "x/(tpi-t1)", "z/(tpi-t2)"]
W17 = ["W25", "W75"] + [f"W{p}/{d}" for p in (25, 50, 75) for d in ("t1", "t2", "t3", "dT", "tpi")]
D16 = ["a1", "ta1", "a2", "ta2", "b1", "tb1", "b2", "tb2", "b2/a2", "b1/a1", "ta1/tpp", "tb1/tpp",
       "tb2/tpp", "ta2/tpp", "(ta1-ta2)/tpp", "(tb1-tb2)/tpp"]
DT18 = [f"{a}/{d}" for d in ("dT", "t1", "t2", "t3", "tpi", "tpp") for a in ("Height", "Weight", "BMI")]
F16 = ["peak1", "peak2", "peak3", "freq1", "freq2", "freq3", "A0-2", "A2-5", "A0-2/A2-5", "peak1/peak2",
       "peak1/peak3", "freq1/freq2", "freq1/freq3", "fmax", "|X(fmax)|", "E(fmax±df)/E"]
S10 = ["mean", "median", "std", "p25", "MAD", "IQR", "skewness", "kurtosis", "shannon_entropy",
       "spectral_entropy"]
DEMO6 = ["Height", "Weight", "Gender", "Age", "BMI", "HR"]
FEATURE_NAMES = T24 + W17 + D16 + DT18 + F16 + S10 + DEMO6
assert len(FEATURE_NAMES) == 107
LITERATURE = FEATURE_NAMES[0:24] + FEATURE_NAMES[41:58]          # features 1–24 and 42–58

_SOS = None


def _preprocess(x, fs):
    global _SOS
    if _SOS is None:
        _SOS = butter(6, 25.0, btype="low", fs=fs, output="sos")
    return detrend_poly(sosfiltfilt(_SOS, zscore(x)), deg=3)


def _notch_chowdhury(c, sys, dia, fs):
    """Line from systolic to diastolic peak, subtract, argmin, refine in ±25 ms."""
    if dia - sys < 3:
        return None
    t = np.arange(sys, dia + 1)
    line = np.interp(t, [sys, dia], [c[sys], c[dia]])
    n0 = sys + int(np.argmin(c[sys:dia + 1] - line))
    h = max(1, int(round(0.025 * fs)))
    lo, hi = max(sys + 1, n0 - h), min(dia - 1, n0 + h)
    if hi <= lo:
        return n0
    return lo + int(np.argmin(c[lo:hi + 1]))


def _first(v, start, kind):
    if start is None or start >= len(v) - 2:
        return None
    p, _ = find_peaks(v[start:] if kind == "max" else -v[start:])
    return start + int(p[0]) if len(p) else None


def _cycle(c, fs, tpp, demo):
    d1, d2 = derivatives(c, fs)
    sys = int(np.argmax(c))
    _, dia, _ = notch_dia_generic(c, d1, d2, sys)
    if dia is None:
        return None
    notch = _notch_chowdhury(c, sys, dia, fs)
    if notch is None:
        return None
    x, y, z = c[sys], c[dia], c[notch]
    tpi = (len(c) - 1) / fs
    t1, t2, t3 = sys / fs, notch / fs, dia / fs
    dT = t3 - t1
    W = {}
    for p in (25, 50, 75):
        ws, wd = width_at(c, sys, p / 100)
        W[p] = (ws + wd) / fs
    A1 = np.trapz(c[:notch + 1]) / fs
    A2 = np.trapz(c[notch:]) / fs
    t24 = [x, y, z, t1, t2, t3, dT, tpi, tpp, W[50], safe_div(A1, A2), safe_div(y, x), safe_div(x - y, x),
           safe_div(t1, x), safe_div(y, tpi - t3), safe_div(t1, tpp), safe_div(t2, tpp), safe_div(t3, tpp),
           safe_div(dT, tpp), safe_div(z, x), safe_div(t2, z), safe_div(t3, y), safe_div(x, tpi - t1),
           safe_div(z, tpi - t2)]
    w17 = [W[25], W[75]] + [safe_div(W[p], d) for p in (25, 50, 75) for d in (t1, t2, t3, dT, tpi)]

    ia1 = int(np.argmax(d1[:sys + 1]))
    ib1 = _first(d1, ia1 + 1, "min")
    ia2 = _first(d2, ia1 + 1, "max")
    ib2 = _first(d2, ia2 + 1, "min") if ia2 is not None else None
    v = lambda arr, i: arr[i] if i is not None else np.nan          # noqa: E731
    tt = lambda i: i / fs if i is not None else np.nan               # noqa: E731
    a1, b1, a2, b2 = d1[ia1], v(d1, ib1), v(d2, ia2), v(d2, ib2)
    ta1, tb1, ta2, tb2 = tt(ia1), tt(ib1), tt(ia2), tt(ib2)
    d16 = [a1, ta1, a2, ta2, b1, tb1, b2, tb2, safe_div(b2, a2), safe_div(b1, a1), safe_div(ta1, tpp),
           safe_div(tb1, tpp), safe_div(tb2, tpp), safe_div(ta2, tpp), safe_div(ta1 - ta2, tpp),
           safe_div(tb1 - tb2, tpp)]
    dt18 = [safe_div(demo[a], d) for d in (dT, t1, t2, t3, tpi, tpp) for a in ("Height", "Weight", "BMI")]
    return t24 + w17 + d16 + dt18


def _spectral(f, fs):
    n = len(f)
    mag = np.abs(np.fft.rfft(f, n=n)) / n
    freqs = np.fft.rfftfreq(n, 1 / fs)
    p, _ = find_peaks(mag, prominence=0.05 * mag.max())
    p = p[freqs[p] > 0.3][:3]                                       # first three peaks (frequency order)
    pk = list(mag[p]) + [np.nan] * (3 - len(p))
    fq = list(freqs[p]) + [np.nan] * (3 - len(p))
    band = lambda lo, hi: np.trapz(mag[(freqs >= lo) & (freqs <= hi)], freqs[(freqs >= lo) & (freqs <= hi)])  # noqa
    A02, A25 = band(0, 2), band(2, 5)
    k = int(np.argmax(mag[1:])) + 1
    fmax = freqs[k]
    df = 0.25
    e = mag ** 2
    ratio = e[(freqs >= fmax - df) & (freqs <= fmax + df)].sum() / e.sum()
    return pk + fq + [A02, A25, safe_div(A02, A25), safe_div(pk[0], pk[1]), safe_div(pk[0], pk[2]),
                      safe_div(fq[0], fq[1]), safe_div(fq[0], fq[2]), fmax, mag[k], ratio], mag


def _stats(f, mag):
    hist, _ = np.histogram(f, bins=32)
    p = hist[hist > 0] / hist.sum()
    psd = mag[1:] ** 2
    q = psd / psd.sum()
    q = q[q > 0]
    q25, q75 = np.percentile(f, [25, 75])
    return [f.mean(), np.median(f), f.std(ddof=1), q25, np.mean(np.abs(f - f.mean())), q75 - q25,
            skew(f), kurtosis(f), -np.sum(p * np.log2(p)), -np.sum(q * np.log2(q)) / np.log2(len(psd))]


def segment_features(raw, fs, demo):
    f = _preprocess(raw, fs)
    onsets, peaks = detect_beats(f, fs)
    spec, mag = _spectral(f, fs)
    stats = _stats(f, mag)
    n_cyc = 0
    if len(onsets) >= 2:
        tpp_all = np.diff(peaks) / fs if len(peaks) > 1 else np.array([np.nan])
        per = []
        for k, (a, b) in enumerate(zip(onsets[:-1], onsets[1:])):
            tpp = tpp_all[min(k, len(tpp_all) - 1)]
            r = _cycle(f[a:b + 1] - f[a], fs, tpp, demo)
            if r is not None:
                per.append(r)
        n_cyc = len(per)
        cyc = list(np.nanmedian(np.asarray(per, float), axis=0)) if per else [np.nan] * 75
        hr = 60.0 / np.median(np.diff(peaks) / fs) if len(peaks) > 1 else np.nan
    else:
        cyc, hr = [np.nan] * 75, np.nan
    demo6 = [demo["Height"], demo["Weight"], demo["Gender"], demo["Age"], demo["BMI"], hr]
    return cyc + spec + stats + demo6 + [n_cyc]


def extract(ppg, demo: pd.DataFrame, fs, n_jobs=-1) -> pd.DataFrame:
    recs = demo.to_dict("records")
    import warnings
    def run(x, d):                                                    # noqa: E306
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return segment_features(x, fs, d)
    rows = Parallel(n_jobs=n_jobs, batch_size=64)(delayed(run)(x, d) for x, d in zip(ppg, recs))
    return pd.DataFrame(rows, columns=FEATURE_NAMES + ["n_valid_cycles"])
