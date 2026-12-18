"""
Feature extraction of Nishan et al. 2024 (Heliyon 10, e27779), Table 2:
46 features from the best PPG cycle (PPG_B), its 1st/2nd derivatives and the
spectrum, + age and gender = 48 features.

Pre-processing (paper §3.2): min-max normalisation (Eq. 2) → 7th-order low-pass
Butterworth.  The cut-off frequency is not reported; 10 Hz is used (the PPG-BP
hardware band was 0.5–12 Hz and PulseDB's PPG is already band-limited to ≈ 8 Hz,
so the filter mostly removes residual noise).  Zero-phase filtering is used so
that fiducial times are not delayed.

Best-cycle selection (paper Algorithm 1): cycles are delimited by consecutive
minima; a cycle is valid when the systolic peak x exceeds the diastolic peak y
and the dicrotic notch z lies above both the start and end minima; PPG_B is the
valid cycle with the largest systolic amplitude.  Adaptation: in ≈ 1/3 of
PulseDB segments no cycle shows a visible diastolic peak, so no cycle is valid
under Algorithm 1; there the cycle with the largest systolic amplitude is used
and notch / diastolic peak are located with the derivative-based fallback of
common.ppg.notch_dia_generic (flag column `fallback_cycle`).

Fiducial definitions (amplitudes measured above the cycle onset, times from the
cycle onset, in seconds):
  x, y, z   systolic peak, diastolic peak, dicrotic notch amplitudes
  t1,t2,t3  times of x, z, y;  tpi = cycle duration
  w         full width at half the systolic amplitude
  A1, A2, A3 areas onset→x, x→z, z→end   (IPA = A3/(A1+A2), sVRI = (A2+A3)/A1)
  PPG' (VPG): l1 = cycle start, a1 = max, b1 = first min after a1,
              e1 = first local max after b1 (diastolic wave), tl1 = VPG period
  PPG'' (APG): l2 = cycle start, a2 = first max, b2 = first min after a2,
               e2 = first local max after b2
  spectrum : |FFT| of the whole pre-processed 10-s segment (mean removed); the
             three largest spectral peaks (fundamental + harmonics) give
             f_base, f2nd, f3rd and their magnitudes.  (The paper's 2.1-s
             signals are ≈ 2 cycles long, so its spectrum is effectively that
             of the recording; a single 1-s cycle has 1.25-Hz resolution.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import find_peaks

from related_works.common.ppg import (butter_lowpass, derivatives, detect_beats, minmax,
                                      notch_dia_generic, safe_div, width_at)

FEATURE_NAMES = [
    "x", "y", "z", "tpi", "y/x", "(x-y)/x", "z/x", "(y-x)/x", "t1", "t2", "t3", "dT", "w",
    "IPA_A3/(A1+A2)", "sVRI_(A2+A3)/A1", "t1/x", "y/(tpi-t3)", "t1/tpi", "t2/tpi", "t3/tpi", "dT/tpi",
    "ta1", "tb1", "te1", "tl1", "ta1/tpi", "tb1/tpi", "te1/tpi", "tl1/tpi",
    "b2/a2", "e2/a2", "(b2+e2)/a2", "ta2", "tb2", "ta2/tpi", "tb2/tpi", "(ta1+ta2)/tpi",
    "(tb1+tb2)/tpi", "(te1+t2)/tpi", "(tl1+t3)/tpi",
    "f_base", "|s_base|", "f_2nd", "|s_2nd|", "f_3rd", "|s_3rd|",
    "Gender", "Age",
]
LP_CUTOFF_HZ = 10.0


def _first_peak_after(v, start, kind="max"):
    seg = v[start:] if kind == "max" else -v[start:]
    p, _ = find_peaks(seg)
    return start + int(p[0]) if len(p) else None


def _cycle_fiducials(c, fs):
    """Algorithm-1 style fiducials (consecutive extrema).  Returns dict or None."""
    sys = int(np.argmax(c))
    mx, _ = find_peaks(c[sys + 1:], prominence=0.01 * np.ptp(c))
    if not len(mx):
        return None
    dia = sys + 1 + int(mx[0])
    notch = sys + int(np.argmin(c[sys:dia + 1]))
    if not (sys < notch < dia):
        return None
    x, y, z = c[sys], c[dia], c[notch]
    if x > y and z > c[0] and z > c[-1]:
        return {"sys": sys, "notch": notch, "dia": dia}
    return None


def _spectrum_peaks(f, fs):
    s = f - f.mean()
    mag = np.abs(np.fft.rfft(s)) / len(s)
    freqs = np.fft.rfftfreq(len(s), 1 / fs)
    p, _ = find_peaks(mag)
    p = p[freqs[p] >= 0.3]
    if len(p) < 3:
        return [np.nan] * 6
    top = p[np.argsort(mag[p])[::-1][:3]]
    top = top[np.argsort(freqs[top])]           # base, 2nd, 3rd in frequency order
    out = []
    for k in top:
        out += [freqs[k], mag[k]]
    return out


def segment_features(raw, fs):
    f = butter_lowpass(minmax(raw), fs, LP_CUTOFF_HZ, order=7)
    onsets, peaks = detect_beats(f, fs)
    if len(onsets) < 2:
        return [np.nan] * 46 + [1.0]
    cycles = [(a, b) for a, b in zip(onsets[:-1], onsets[1:])]

    # ---- Algorithm 1: valid cycles, best = largest systolic amplitude --------
    best, best_amp, fallback = None, -np.inf, 0.0
    for a, b in cycles:
        c = f[a:b + 1] - f[a]
        fid = _cycle_fiducials(c, fs)
        if fid is not None and c[fid["sys"]] > best_amp:
            best, best_amp = (a, b, fid), c[fid["sys"]]
    if best is None:                                   # no valid cycle → fallback
        fallback = 1.0
        amps = [np.max(f[a:b + 1] - f[a]) for a, b in cycles]
        a, b = cycles[int(np.argmax(amps))]
        c = f[a:b + 1] - f[a]
        d1, d2 = derivatives(c, fs)
        sys = int(np.argmax(c))
        notch, dia, _ = notch_dia_generic(c, d1, d2, sys)
        if notch is None:
            return [np.nan] * 46 + [fallback]
        best = (a, b, {"sys": sys, "notch": notch, "dia": dia})

    a, b, fid = best
    c = f[a:b + 1] - f[a]
    d1, d2 = derivatives(c, fs)
    sys, notch, dia = fid["sys"], fid["notch"], fid["dia"]
    x, y, z = c[sys], c[dia], c[notch]
    tpi = (len(c) - 1) / fs
    t1, t2, t3 = sys / fs, notch / fs, dia / fs
    dT = t3 - t1
    ws, wd = width_at(c, sys, 0.5)
    w = (ws + wd) / fs
    A1 = np.trapz(c[:sys + 1]) / fs
    A2 = np.trapz(c[sys:notch + 1]) / fs
    A3 = np.trapz(c[notch:]) / fs

    # ---- VPG (PPG') ---------------------------------------------------------
    ia1 = int(np.argmax(d1[:sys + 1]))
    ib1 = _first_peak_after(d1, ia1 + 1, "min")
    ie1 = _first_peak_after(d1, ib1 + 1, "max") if ib1 is not None else None
    ta1 = ia1 / fs
    tb1 = (ib1 - ia1) / fs if ib1 is not None else np.nan
    te1 = ie1 / fs if ie1 is not None else np.nan
    tl1 = tpi                                             # l1 → next l1 = VPG period
    # ---- APG (PPG'') ---------------------------------------------------------
    ia2 = int(np.argmax(d2[:max(ia1, 2) + 1]))           # a-wave precedes max upstroke
    ib2 = _first_peak_after(d2, ia2 + 1, "min")
    ie2 = _first_peak_after(d2, ib2 + 1, "max") if ib2 is not None else None
    a2v = d2[ia2]
    b2v = d2[ib2] if ib2 is not None else np.nan
    e2v = d2[ie2] if ie2 is not None else np.nan
    ta2 = ia2 / fs
    tb2 = ib2 / fs if ib2 is not None else np.nan

    feats = [
        x, y, z, tpi, safe_div(y, x), safe_div(x - y, x), safe_div(z, x), safe_div(y - x, x),
        t1, t2, t3, dT, w, safe_div(A3, A1 + A2), safe_div(A2 + A3, A1), safe_div(t1, x),
        safe_div(y, tpi - t3), t1 / tpi, t2 / tpi, t3 / tpi, dT / tpi,
        ta1, tb1, te1, tl1, ta1 / tpi, tb1 / tpi, te1 / tpi, tl1 / tpi,
        safe_div(b2v, a2v), safe_div(e2v, a2v), safe_div(b2v + e2v, a2v), ta2, tb2,
        ta2 / tpi, tb2 / tpi, (ta1 + ta2) / tpi, (tb1 + tb2) / tpi, (te1 + t2) / tpi, (tl1 + t3) / tpi,
    ] + _spectrum_peaks(f, fs)
    return feats + [fallback]


def extract(ppg, demo, fs, n_jobs=-1) -> pd.DataFrame:
    rows = Parallel(n_jobs=n_jobs, batch_size=128)(delayed(segment_features)(x, fs) for x in ppg)
    df = pd.DataFrame(rows, columns=FEATURE_NAMES[:46] + ["fallback_cycle"])
    df["Gender"] = demo["Gender"].to_numpy()
    df["Age"] = demo["Age"].to_numpy()
    return df
