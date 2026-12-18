"""
Related-work features of the final CNN-COIN, computed from raw PPG segments.

    from cnn_coin_final.features import related_work_features
    F = related_work_features(ppg, fs=125)        # DataFrame, columns 'chowdhury:…', 'nishan:…'

Uses the re-implemented extractors of Chowdhury 2020 [22] and Nishan 2024 [21]
(related_works/ref22_*/features.py, related_works/ref21_*/features.py). None of
the selected features depends on demographics, so the demographic inputs of the
Chowdhury extractor are filled with NaN. The 7 morphology features are not
computed here (they are stored in SQI/subsets/*_labelled.npz).

Self-test (compares with the cached features used for training):
    env/bin/python -m cnn_coin_final.features
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from cnn_coin_final.pipeline import SELECTED


def related_work_features(ppg: np.ndarray, fs: float = 125.0, only_selected: bool = True,
                          n_jobs: int = -1) -> pd.DataFrame:
    from related_works.ref21_nishan2024_svr.features import extract as nishan
    from related_works.ref22_chowdhury2020_gpr.features import extract as chowdhury
    demo = pd.DataFrame({c: np.full(len(ppg), np.nan) for c in ("Age", "BMI", "Gender", "Height", "Weight")})
    ch = chowdhury(ppg, demo, fs, n_jobs=n_jobs).add_prefix("chowdhury:")
    ni = nishan(ppg, demo, fs, n_jobs=n_jobs).add_prefix("nishan:")
    df = pd.concat([ch, ni], axis=1).replace([np.inf, -np.inf], np.nan)
    if only_selected:
        sel = json.loads(SELECTED.read_text())
        df = df[sorted({c for cols in sel.values() for c in cols})]
    return df


if __name__ == "__main__":
    from experiments.common import feature_table, get_dataset
    ds = get_dataset()
    idx = np.random.default_rng(0).choice(len(ds), 200, replace=False)
    new = related_work_features(ds.ppg[idx], ds.fs)
    ref = feature_table(ds).iloc[idx][new.columns].reset_index(drop=True)
    ok = np.isclose(new.to_numpy(float), ref.to_numpy(float), rtol=1e-6, atol=1e-9, equal_nan=True)
    print(f"  {ok.mean() * 100:.2f}% of {ok.size} values identical to the cached features")
