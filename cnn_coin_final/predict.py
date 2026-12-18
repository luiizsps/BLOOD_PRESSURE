"""
Inference with the final CNN-COIN.

    from cnn_coin_final.predict import load, predict
    model, prep = load("sbp")                 # seed 42 by default
    y = predict(model, prep, ppg, features)   # ppg: (N, 1250) raw PPG at 125 Hz
                                              # features: DataFrame with prep["columns"]

`features` holds the 7 mPTP morphology features (stored in the labelled
PulseDB subsets) and the 10 related-work features (cnn_coin_final.features
computes them from raw PPG). Patient-level BP = mean of a patient's segment
predictions.

Self-test (reproduces the stored predictions of the whole dataset):
    env/bin/python -m cnn_coin_final.predict
"""
from __future__ import annotations

import json

import numpy as np

from cnn_coin_final.pipeline import MODELS, SEED, apply_preprocessing


def load(target: str, seed: int = SEED):
    import tensorflow as tf
    from experiments.cnn_coin import build
    from related_works.common.data import load_dataset
    prep = json.loads((MODELS / target / "preprocessing.json").read_text())
    info = json.loads((MODELS / target / f"seed{seed}" / "train_info.json").read_text())
    # the COIN output bounds/bias are initialised from the training targets; the trained
    # values are overwritten by load_weights, so any y with the same min/max works
    y_tr = prep.get("y_train_range")
    if y_tr is None:
        ds = load_dataset(verbose=False)
        y = ds.y(target)[ds.idx("train")]
        y_tr = [float(y.min()), float(y.mean()), float(y.max())]
        prep["y_train_range"] = y_tr
        (MODELS / target / "preprocessing.json").write_text(json.dumps(prep, indent=2))
    model = build(tf, 1250, 1, info["n_features"], np.asarray(y_tr, np.float32))
    model.load_weights(MODELS / target / f"seed{seed}" / "model.weights.h5")
    return model, prep


def predict(model, prep: dict, ppg: np.ndarray, features) -> np.ndarray:
    x = np.asarray(ppg, np.float64)
    x = ((x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6))[..., None].astype(np.float32)
    F = apply_preprocessing(features[prep["columns"]].to_numpy(float), prep)
    return model.predict([x, F], batch_size=512, verbose=0).reshape(-1)


if __name__ == "__main__":
    from experiments.common import feature_table, get_dataset
    from related_works.common.dl import setup_tf
    setup_tf(4)
    ds = get_dataset()
    df = feature_table(ds)
    for t in ("sbp", "dbp"):
        m, p = load(t)
        y = predict(m, p, ds.ppg, df)
        ref = np.load(MODELS / t / f"seed{SEED}" / "pred_all.npy")
        print(f"  {t.upper()}: max |Δ| vs stored predictions = {np.abs(y - ref).max():.4f} mmHg")
