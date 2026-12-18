"""
Final CNN-COIN model: configuration and input pipeline.

Model   CNN (4 × Conv1D) → 16-d tanh embedding ‖ 17 hand-crafted features → COIN regressor
Inputs  * 10-s PPG segment (1250 samples @ 125 Hz), per-segment z-score
        * 7 mPTP morphology features (the article's set)
        * 10 related-work features selected by RReliefF on the training patients
          from the Chowdhury 2020 [22], Nishan 2024 [21] and Samimi 2023 [24] pools,
          with every demographic / demographic-derived feature excluded beforehand
          (the 10 differ between SBP and DBP; see selected_features.json)
        No demographic data (age, sex, height, weight, BMI) is used.
Prep    feature NaN → training median; MinMax [0, 1] fitted on the training patients
Train   one run, random seed 42

The architecture/training code is experiments/cnn_coin.py (a port of
SQI/train_ppg_cnn_coin_v5.py); data/split/metrics come from related_works/common.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import MORPH_COLS, columns, feature_table, get_dataset  # noqa: E402

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
SELECTED = HERE / "selected_features.json"
SEED = 42                      # fixed random seed of the reported model
K_RW = 10
TARGETS = ("sbp", "dbp")


def select_related_work_features(df, ds, target: str) -> list[str]:
    """RReliefF (k=10 neighbours, σ=50, 3000 training instances, seed 0) on the training
    patients only; returns the 10 best related-work features (cached in selected_features.json)."""
    sel = json.loads(SELECTED.read_text()) if SELECTED.exists() else {}
    if target not in sel:
        from related_works.common.feature_selection import rrelieff
        pool = columns(df, ["chowdhury", "nishan", "ibi"], demographics=False)
        tr = ds.idx("train")
        w = rrelieff(df[pool].to_numpy(float)[tr], ds.y(target)[tr], k=10, max_instances=3000, seed=0)
        sel[target] = [pool[i] for i in np.argsort(w)[::-1][:K_RW]]
        SELECTED.write_text(json.dumps(sel, indent=2))
    return sel[target]


def feature_columns(df, ds, target: str) -> list[str]:
    return [f"morph:{c}" for c in MORPH_COLS] + select_related_work_features(df, ds, target)


def fit_preprocessing(F_raw: np.ndarray, train_idx: np.ndarray, cols: list[str]) -> dict:
    """Training-set statistics needed to reproduce the feature input at inference time."""
    med = np.nanmedian(F_raw[train_idx], axis=0)
    F = np.where(np.isnan(F_raw), med, F_raw)
    return {"columns": cols, "median": med.tolist(),
            "min": F[train_idx].min(0).tolist(), "max": F[train_idx].max(0).tolist()}


def apply_preprocessing(F_raw: np.ndarray, prep: dict) -> np.ndarray:
    med, lo, hi = (np.asarray(prep[k], float) for k in ("median", "min", "max"))
    F = np.where(np.isnan(F_raw), med, F_raw)
    rng = np.where(hi - lo == 0, 1.0, hi - lo)           # sklearn MinMaxScaler convention
    return ((F - lo) / rng).astype(np.float32)


def load_inputs(target: str, ds=None, df=None):
    """Dataset, PPG input, scaled features and preprocessing parameters for one target."""
    from experiments.cnn_coin import ppg_input
    ds = ds if ds is not None else get_dataset()
    df = df if df is not None else feature_table(ds)
    cols = feature_columns(df, ds, target)
    F_raw = df[cols].to_numpy(float)
    prep = fit_preprocessing(F_raw, ds.idx("train"), cols)
    return ds, ppg_input(ds, 1), apply_preprocessing(F_raw, prep), prep
