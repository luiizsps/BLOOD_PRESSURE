"""
Replication of ref. [17]: Mahardika T. et al., "PPG signals-based blood-pressure
estimation using grid search in hyperparameter optimization methods and deep
learning models", Diagnostics 13, 2566, 2023. CNN-LSTM model.

Pipeline (paper §2.2–2.4, Fig. 2 and Fig. 7) on the CNN-COIN split:
  1. db4 DWT, 8 levels. A8 (< 0.24 Hz baseline) and D1–D2 (> 15.6 Hz noise) are
     zeroed, then the signal is reconstructed.
  2. Systolic peaks. Windows of two peak-to-peak cycles, overlapping by one cycle,
     spline-resampled to 200 samples (min-max scaled per window).
  3. Training rows only: the paper's abnormal-BP filter (SBP ≥ 200, DBP ≥ 120,
     SBP ≤ 80, DBP ≤ 40). Test is never filtered.
  4. 1D CNN-LSTM from Fig. 7: Conv(8,2,1), Conv(16,4,1), MaxPool(2,2), Conv(32,6,1),
     Conv(32,8,2), Conv(64,10,2), MaxPool(2,2) [(filters, kernel, stride), ReLU],
     then Dropout 0.1, LSTM(32), Dropout 0.1, FC 32, FC 16, output 1.
  5. One model per target, MSE loss, the grid-search winners of the paper (§3.1):
     SBP = Adadelta lr 1e-3 bs 64; DBP = RMSprop lr 1e-3 bs 64.
     Both optimisers are run for both targets; the headline is the one with the lower
     validation MAE (the paper's own selection was a grid search).
  6. Early stopping on the validation patients (patience 10, max 100 epochs).
     Segment estimate = mean of its window estimates; patient = mean of segments.
  3 seeds; representative seed = median validation MAE.

Run:  env/bin/python -m related_works.ref17_mahardika2023_cnn_lstm.run
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
from joblib import Parallel, delayed
from scipy.interpolate import CubicSpline
from scipy.signal import find_peaks

from related_works.common.data import FS, load_dataset, verify_against_reference
from related_works.common.dl import (predict, seed_summary, segment_mean, set_seed, setup_tf,
                                     train_keras)
from related_works.common.evaluation import evaluate_and_save, save_json

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CACHE = HERE / "cache"
WIN = 200
SEEDS = [0, 1, 2]
OPTIMISERS = {"Adadelta": dict(lr=1e-3, batch=64), "RMSprop": dict(lr=1e-3, batch=64)}
PAPER_OPT = {"SBP": "Adadelta", "DBP": "RMSprop"}
MAX_EPOCHS, PATIENCE = 100, 10


# ─────────────────────────────────────────────────────────────────────────────
#  Pre-processing
# ─────────────────────────────────────────────────────────────────────────────

def dwt_denoise(x: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                    # level 8 > max level for 1250 samples
        c = pywt.wavedec(x, "db4", level=8)
    c[0] = np.zeros_like(c[0])                            # A8: baseline drift
    c[-1] = np.zeros_like(c[-1])                          # D1: 31–62 Hz
    c[-2] = np.zeros_like(c[-2])                          # D2: 15.6–31 Hz
    return pywt.waverec(c, "db4")[: len(x)]


def _resample(w: np.ndarray, n: int = WIN) -> np.ndarray:
    t = np.linspace(0, 1, len(w))
    r = CubicSpline(t, w)(np.linspace(0, 1, n))
    rng = np.ptp(r)
    return ((r - r.min()) / rng if rng > 0 else r * 0).astype(np.float32)


def segment_windows(raw: np.ndarray, fs: float = FS) -> np.ndarray:
    x = dwt_denoise(raw.astype(float))
    pk, _ = find_peaks(x, distance=int(0.33 * fs), prominence=0.15 * np.ptp(x))
    wins = [_resample(x[pk[i]: pk[i + 2] + 1]) for i in range(len(pk) - 2)]
    if not wins:                                          # < 3 peaks: first 2 s as one window
        wins = [_resample(x[: int(2 * fs)])]
    return np.stack(wins)


def load_windows(ds):
    CACHE.mkdir(exist_ok=True)
    f = CACHE / "windows.npz"
    if f.exists():
        d = np.load(f)
        if len(d["n_per_seg"]) == len(ds):
            return d["X"], d["seg"], d["n_per_seg"]
    print("  segmenting PPG into 2-cycle windows …")
    t0 = time.time()
    res = Parallel(n_jobs=4)(delayed(segment_windows)(p) for p in ds.ppg)
    n = np.array([len(r) for r in res])
    X = np.concatenate(res)[..., None]
    seg = np.repeat(np.arange(len(ds)), n)
    np.savez_compressed(f, X=X, seg=seg, n_per_seg=n)
    print(f"  done in {time.time() - t0:.0f}s")
    return X, seg, n


# ─────────────────────────────────────────────────────────────────────────────
#  Model (Fig. 7)
# ─────────────────────────────────────────────────────────────────────────────

def build_model(tf):
    L = tf.keras.layers
    inp = L.Input((WIN, 1))
    x = L.Conv1D(8, 2, strides=1, activation="relu")(inp)
    x = L.Conv1D(16, 4, strides=1, activation="relu")(x)
    x = L.MaxPooling1D(2, 2)(x)
    x = L.Conv1D(32, 6, strides=1, activation="relu")(x)
    x = L.Conv1D(32, 8, strides=2, activation="relu")(x)
    x = L.Conv1D(64, 10, strides=2, activation="relu")(x)
    x = L.MaxPooling1D(2, 2)(x)                          # (8, 64) feature sequence
    x = L.Dropout(0.1)(x)
    x = L.LSTM(32)(x)
    x = L.Dropout(0.1)(x)
    x = L.Dense(32, activation="relu")(x)
    x = L.Dense(16, activation="relu")(x)
    out = L.Dense(1)(x)
    return tf.keras.Model(inp, out)


def make_opt(tf, name, lr):
    return {"Adadelta": tf.keras.optimizers.Adadelta, "RMSprop": tf.keras.optimizers.RMSprop}[name](
        learning_rate=lr)


def main():
    tf = setup_tf()
    ds = load_dataset()
    verify_against_reference(ds)
    X, wseg, n_per_seg = load_windows(ds)
    print(f"  windows: {len(X):,} (median {int(np.median(n_per_seg))} per segment; "
          f"{(n_per_seg == 1).sum()} segments with a single/fallback window)")
    split_w = ds.split[wseg]
    rows = []
    for target in ("SBP", "DBP"):
        y_seg = ds.y(target.lower())
        y_w = y_seg[wseg]
        lab = ds.labels[wseg]
        abnormal = (lab[:, 0] >= 200) | (lab[:, 1] >= 120) | (lab[:, 0] <= 80) | (lab[:, 1] <= 40)
        tr = (split_w == "train") & ~abnormal
        va = split_w == "val"
        mu, sd = y_w[tr].mean(), y_w[tr].std()
        for opt_name, hp in OPTIMISERS.items():
            cfg = f"CNN_LSTM_{opt_name}"
            for seed in SEEDS:
                out_dir = OUT / target.lower() / cfg / f"seed{seed}"
                if (out_dir / "patient_metrics_summary.csv").exists() and (out_dir / "model.keras").exists():
                    print(f"  ✓ {target} {cfg} seed{seed} (cached)")
                else:
                    print(f"\n  ▶ {target} | {cfg} | seed {seed}")
                    set_seed(seed)
                    model = build_model(tf)
                    model.compile(optimizer=make_opt(tf, opt_name, hp["lr"]), loss="mse")
                    model, hist, secs = train_keras(model, X[tr], (y_w[tr] - mu) / sd, X[va],
                                                    (y_w[va] - mu) / sd, batch_size=hp["batch"],
                                                    max_epochs=MAX_EPOCHS, patience=PATIENCE,
                                                    out_dir=out_dir, verbose=0)
                    pw = predict(model, X).ravel() * sd + mu
                    p_seg = segment_mean(pw, wseg, len(ds))
                    preds = {s: p_seg[ds.idx(s)] for s in ("train", "val", "test")}
                    evaluate_and_save(preds, ds, target.lower(), out_dir, title=f"{cfg} seed{seed} ({target})")
                    model.save(out_dir / "model.keras")
                    save_json({"target_mean": mu, "target_sd": sd, "epochs": len(hist),
                               "best_epoch": int(hist["val_loss"].idxmin()) + 1, "seconds": secs,
                               "optimizer": opt_name, **hp, "n_params": model.count_params()},
                              out_dir / "train_info.json")
                    print(f"    {len(hist)} epochs, {secs / 60:.1f} min")
                    tf.keras.backend.clear_session()
                import json
                info = json.loads((out_dir / "train_info.json").read_text())
                v = pd.read_csv(out_dir / "patient_metrics_val.csv").iloc[0]
                t = pd.read_csv(out_dir / "patient_metrics_test.csv").iloc[0]
                rows.append({"config": cfg, "target": target, "seed": seed, "n_params": info["n_params"],
                             "epochs": info["epochs"],
                             **{f"val_{k}": v[k] for k in ("MAE", "RMSE", "STD", "ME", "R2")},
                             **{f"test_{k}": t[k] for k in ("MAE", "RMSE", "STD", "ME", "R2")}})
                pd.DataFrame(rows).to_csv(OUT / "summary_per_seed.csv", index=False)

    per_seed = pd.DataFrame(rows)
    # Headline = the optimiser with the lowest mean VALIDATION MAE (the paper chose its optimiser by
    # grid search; the paper's own winners are among the candidates). Test is never used here.
    vm = per_seed.groupby(["target", "config"]).val_MAE.mean()
    headline = {t: vm[t].idxmin() for t in ("SBP", "DBP")}
    print("  validation-selected headline:", headline, "(paper's winners:", PAPER_OPT, ")")
    agg = seed_summary(per_seed, headline, OUT, "Mahardika et al. 2023 (ref 17)", SEEDS)
    print("\n", agg.round(3).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
