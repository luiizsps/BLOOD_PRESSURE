"""
CNN-COIN as in the article (SQI/train_ppg_cnn_coin_v5.py, --features morph demo),
generalised so that experiments can change the PPG input channels and the
hand-crafted features that go into COIN.

Kept identical to v5
  * PPGFeatureExtractor: input BN → 4 × (Conv1D 'same' → ELU → MaxPool 2 → BN),
    filters 64/32/16/16, kernels 15/7/5/5 → GAP → Dropout 0.3 → tanh
  * COIN: 1 unit, 8-bit thermometer encoding on [-1, 1], 32 tuples × 4 bits,
    STE ω (option 'ternary_ste', threshold 0.25 — mlcoin_lib implements it as
    binary ω ∈ {−1, +1}), bounded linear output in
    [min(y_train) − 5, max(y_train) + 5], β initialised at mean(y_train)
  * Adam lr 1e-3, Huber δ = 10, batch 64, ≤ 100 epochs, ReduceLROnPlateau
    (×0.5, patience 10, min 1e-5), early stopping patience 20 (best weights)
  * PPG: per-segment z-score; features: MinMax [0, 1] fitted on training rows,
    NaN → 0 (as SQI/load_data.py)
Differences
  * The MinMax scalers are fitted on the final training patients only (v5 fitted
    them on the original random split, which held some test patients).
  * Optional extra input channels (PPG′, PPG″, each z-scored per segment).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from experiments.common import ROOT
from related_works.common.evaluation import evaluate_and_save, save_json

sys.path.insert(0, str(ROOT / "SQI"))


def ppg_input(ds, channels: int = 1) -> np.ndarray:
    x = ds.ppg.astype(np.float64)
    out = [x]
    if channels >= 2:
        d1 = np.gradient(x, axis=1)
        out.append(d1)
    if channels >= 3:
        out.append(np.gradient(d1, axis=1))
    z = [(c - c.mean(1, keepdims=True)) / (c.std(1, keepdims=True) + 1e-6) for c in out]
    return np.stack(z, -1).astype(np.float32)


def scale_features(F: np.ndarray | None, ds) -> np.ndarray:
    if F is None or F.shape[1] == 0:
        return np.empty((len(ds), 0), np.float32)
    F = np.nan_to_num(np.asarray(F, np.float32), nan=0.0)
    sc = MinMaxScaler((0, 1)).fit(F[ds.idx("train")])
    return sc.transform(F).astype(np.float32)


def build(tf, ppg_len, channels, n_feat, y_train):
    from mlcoin_lib import MLCoinNetwork
    L = tf.keras.layers
    ppg = tf.keras.Input((ppg_len, channels), name="ppg_input")
    x = L.BatchNormalization(name="input_bn")(ppg)
    for i, (f, k) in enumerate(zip((64, 32, 16, 16), (15, 7, 5, 5))):
        x = L.Conv1D(f, k, padding="same", name=f"conv_{i}")(x)
        x = L.ELU(name=f"elu_{i}")(x)
        x = L.MaxPool1D(2, 2, name=f"pool_{i}")(x)
        x = L.BatchNormalization(name=f"bn_{i}")(x)
    x = L.GlobalAveragePooling1D(name="gap")(x)
    x = L.Dropout(0.3, name="dropout")(x)
    x = L.Activation("tanh", name="cnn_tanh")(x)
    inputs = [ppg]
    if n_feat:
        feat = tf.keras.Input((n_feat,), name="feat_input")
        inputs.append(feat)
        x = L.Concatenate(name="coin_input")([x, feat])
    spec = [{"units": 1, "input_bits": 8, "input_encoding": "thermometer_linear",
             "input_min_value": -1.0, "input_max_value": 1.0, "n_tuples": 32, "tuple_bits": 4,
             "activation": "bounded_linear", "activation_lower_bound": float(y_train.min()) - 5.0,
             "activation_upper_bound": float(y_train.max()) + 5.0, "alpha_initializer": 2.0,
             "alpha_trainable": True, "beta_initializer": float(np.mean(y_train))}]
    coin = MLCoinNetwork(block_specs=spec, omega_quantizer="ternary_ste", ternary_threshold=0.25,
                         beta_quantizer=None, mapping_temperature=0.7, default_encoder_sharpness=10.0,
                         name="coin_regressor")
    return tf.keras.Model(inputs if n_feat else ppg, coin(x))


def train_eval(ds, target: str, X_ppg: np.ndarray, X_feat: np.ndarray, seed: int, out_dir: Path,
               title: str, epochs: int = 100, verbose: int = 0) -> dict:
    """Train one CNN-COIN, evaluate with the article's metrics, save everything."""
    import tensorflow as tf
    from related_works.common.dl import set_seed
    out_dir = Path(out_dir)
    if (out_dir / "train_info.json").exists() and (out_dir / "patient_metrics_summary.csv").exists():
        return json.loads((out_dir / "train_info.json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    y = ds.y(target).astype(np.float32)
    tr, va = ds.idx("train"), ds.idx("val")
    model = build(tf, X_ppg.shape[1], X_ppg.shape[2], X_feat.shape[1], y[tr])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=tf.keras.losses.Huber(delta=10.0),
                  metrics=["mae"])
    inp = (lambda i: X_ppg[i]) if X_feat.shape[1] == 0 else (lambda i: [X_ppg[i], X_feat[i]])
    cbs = [tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-5),
           tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)]
    t0 = time.time()
    h = model.fit(inp(tr), y[tr], validation_data=(inp(va), y[va]), epochs=epochs, batch_size=64,
                  callbacks=cbs, verbose=verbose)
    secs = time.time() - t0
    hist = pd.DataFrame(h.history)
    hist.index.name = "epoch"
    hist.to_csv(out_dir / "history.csv")
    allidx = np.arange(len(ds))
    pred = model.predict(inp(allidx), batch_size=512, verbose=0).reshape(-1)
    evaluate_and_save({s: pred[ds.idx(s)] for s in ("train", "val", "test")}, ds, target, out_dir,
                      title=title, verbose=False)
    np.save(out_dir / "pred_all.npy", pred.astype(np.float32))
    model.save_weights(out_dir / "model.weights.h5")
    info = {"seed": seed, "epochs": len(hist), "best_epoch": int(hist["val_loss"].idxmin()) + 1,
            "seconds": secs, "n_params": int(model.count_params()), "channels": int(X_ppg.shape[2]),
            "n_features": int(X_feat.shape[1])}
    save_json(info, out_dir / "train_info.json")
    tf.keras.backend.clear_session()
    return info
