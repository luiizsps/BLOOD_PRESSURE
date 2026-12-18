"""
Filter feature-selection methods used by the replicated papers.

  rrelieff  — ReliefF for regression (RReliefF, Robnik-Šikonja & Kononenko 2003),
              which is what MATLAB's `relieff(X, y, k)` runs for a continuous y
              (rank-based distance weighting exp(-(rank/sigma)^2), sigma = 50,
              all training instances used as "updates").  Used by Nishan 2024
              and Chowdhury 2020.  Note: Nishan 2024's Eq. (7)-(8) show the
              classification form (hit/miss); for a continuous target the
              regression form is the only well-defined one.
  cfs       — Correlation-based Feature Selection (Hall 1999): merit
              k·r̄_cf / sqrt(k + k(k-1)·r̄_ff) with |Pearson r|, greedy forward
              search.  Used by Nishan 2024 and Chowdhury 2020.
  mrmr      — minimum-Redundancy Maximum-Relevance with the MIQ criterion
              (relevance / mean redundancy) and mutual information estimated on
              equiprobable bins, as in MATLAB's fsrmrmr.  Used by Chowdhury 2020.

All functions must be fitted on TRAINING rows only (the original papers applied
selection to the whole dataset before cross-validation — a leak we do not repeat).
NaNs are replaced by the column median before scoring.
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def _clean(X):
    X = np.asarray(X, dtype=np.float64).copy()
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    bad = ~np.isfinite(X)
    X[bad] = np.take(med, np.nonzero(bad)[1])
    return X


def rrelieff(X, y, k=10, sigma=50.0, max_instances=None, seed=0):
    """Return RReliefF weights (higher = more relevant)."""
    X = _clean(X)
    y = np.asarray(y, dtype=np.float64)
    rng_x = np.ptp(X, axis=0)
    rng_x[rng_x == 0] = 1.0
    Xs = (X - X.min(axis=0)) / rng_x
    ys = (y - y.min()) / (np.ptp(y) or 1.0)

    idx = np.arange(len(X))
    if max_instances and max_instances < len(X):
        idx = np.random.default_rng(seed).choice(len(X), max_instances, replace=False)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="manhattan").fit(Xs)
    _, ind = nn.kneighbors(Xs[idx])
    # drop the query itself (normally column 0; handle exact duplicates robustly)
    nb = np.empty((len(idx), k), dtype=int)
    for r, (q, row) in enumerate(zip(idx, ind)):
        row = row[row != q][:k]
        nb[r] = row if len(row) == k else np.resize(row, k)

    ranks = np.arange(1, k + 1)
    w = np.exp(-(ranks / sigma) ** 2)
    w /= w.sum()                                             # (k,)
    dy = np.abs(ys[idx][:, None] - ys[nb])                   # (m, k)
    dA = np.abs(Xs[idx][:, None, :] - Xs[nb])                # (m, k, F)
    m = len(idx)
    NdC = np.sum(dy * w)
    NdA = np.einsum("mkf,k->f", dA, w)
    NdCdA = np.einsum("mkf,mk,k->f", dA, dy, w)
    return NdCdA / NdC - (NdA - NdCdA) / (m - NdC)


def cfs(X, y, n_features=None, patience=5):
    """Greedy forward CFS.  With n_features=None the search stops after
    `patience` consecutive non-improving additions (Weka BestFirst default) and
    returns the best-merit subset; with n_features=k it returns the first k
    features added (used to match the subset sizes reported by a paper)."""
    X = _clean(X)
    keep = np.ptp(X, axis=0) > 0
    cols = np.flatnonzero(keep)
    Xk = X[:, cols]
    r_cf = np.abs(np.nan_to_num([np.corrcoef(Xk[:, j], y)[0, 1] for j in range(Xk.shape[1])]))
    r_ff = np.abs(np.nan_to_num(np.corrcoef(Xk, rowvar=False)))

    selected, best_subset, best_merit, stall = [], [], -np.inf, 0
    remaining = list(range(Xk.shape[1]))
    limit = n_features or Xk.shape[1]
    while remaining and len(selected) < limit:
        merits = []
        for j in remaining:
            s = selected + [j]
            kk = len(s)
            rcf = r_cf[s].mean()
            rff = (r_ff[np.ix_(s, s)].sum() - kk) / (kk * (kk - 1)) if kk > 1 else 0.0
            merits.append(kk * rcf / np.sqrt(kk + kk * (kk - 1) * rff))
        jbest = int(np.argmax(merits))
        selected.append(remaining.pop(jbest))
        if merits[jbest] > best_merit + 1e-12:
            best_merit, best_subset, stall = merits[jbest], list(selected), 0
        else:
            stall += 1
            if n_features is None and stall >= patience:
                break
    chosen = selected if n_features else best_subset
    return cols[np.asarray(chosen, dtype=int)]


def _qbin(v, bins):
    q = np.quantile(v, np.linspace(0, 1, bins + 1)[1:-1])
    return np.searchsorted(q, v, side="right")


def _mi(a, b, bins):
    joint = np.zeros((bins, bins))
    np.add.at(joint, (a, b), 1)
    joint /= joint.sum()
    pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float(np.sum(joint[nz] * np.log(joint[nz] / (pa @ pb)[nz])))


def mrmr(X, y, n_features, bins=16):
    """Return indices of n_features chosen by MIQ mRMR (ordered by selection)."""
    X = _clean(X)
    F = X.shape[1]
    B = np.column_stack([_qbin(X[:, j], bins) for j in range(F)])
    yb = _qbin(np.asarray(y, float), bins)
    rel = np.array([_mi(B[:, j], yb, bins) for j in range(F)])
    selected = [int(np.argmax(rel))]
    red_sum = np.zeros(F)
    while len(selected) < min(n_features, F):
        last = selected[-1]
        red_sum += np.array([_mi(B[:, j], B[:, last], bins) for j in range(F)])
        score = rel / (red_sum / len(selected) + 1e-12)
        score[selected] = -np.inf
        selected.append(int(np.argmax(score)))
    return np.asarray(selected)
