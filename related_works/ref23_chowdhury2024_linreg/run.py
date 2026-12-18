"""
Replication of ref. [23]: A. Chowdhury et al., "Photoplethysmogram-based heart rate
and blood pressure estimation with hypertension classification", IPEM-Translation
9 (2024) 100024 — on the PulseDB/VitalDB data and protocol of the CNN-COIN paper.

Pipeline (paper §2.3–2.5)
  1. normalisation by a divider block (amplitude scaling; our PulseDB segments are
     already min-max scaled to [0, 1], so this is a no-op)
  2. FIR low-pass, order 81, cut-off 15 Hz
  3. four statistical features over the whole segment: mean, variance,
     absolute energy (Σx²), RMS
  4. multiple linear regression, one model per target (SBP, DBP)

Variant also reported: all eight statistics the authors screened (sum, mean, AE,
RMS, variance, SD, skewness, kurtosis) — they state that the four above were the
best combination.

Run from the repo root:
    env/bin/python -m related_works.ref23_chowdhury2024_linreg.run
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from related_works.common.data import load_dataset, verify_against_reference
from related_works.common.evaluation import save_json
from related_works.common.modeling import ColumnSelector, run_config
from related_works.common.ppg import fir_lowpass

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
FEATURES = ["sum", "mean", "abs_energy", "rms", "variance", "std", "skewness", "kurtosis"]
PAPER_SET = ["mean", "variance", "abs_energy", "rms"]


def extract(ppg: np.ndarray, fs: float) -> pd.DataFrame:
    rows = []
    for x in ppg:
        f = fir_lowpass(x, fs, fc=15.0, order=81)
        rows.append([f.sum(), f.mean(), np.sum(f ** 2), np.sqrt(np.mean(f ** 2)),
                     f.var(), f.std(), skew(f), kurtosis(f)])
    return pd.DataFrame(rows, columns=FEATURES)


def main():
    ds = load_dataset()
    verify_against_reference(ds)
    feats = extract(ds.ppg, ds.fs)
    feats.to_csv(HERE / "features.csv.gz", index=False)
    X = feats.to_numpy()

    configs = {
        "LR_4stats_paper": PAPER_SET,
        "LR_8stats": FEATURES,
    }
    rows = []
    for target in ("sbp", "dbp"):
        for name, cols in configs.items():
            idx = [FEATURES.index(c) for c in cols]
            est = make_pipeline(ColumnSelector(idx), LinearRegression())
            rows.append(run_config(name, est, X, ds, target, OUT, extra={"features": "+".join(cols)}))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False)
    save_json({"headline": "LR_4stats_paper", "paper": "Chowdhury et al. 2024 (ref 23)"},
              OUT / "headline.json")
    print(df[["config", "target", "n_params", "val_MAE", "test_MAE", "test_STD", "test_ME", "test_R2"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
