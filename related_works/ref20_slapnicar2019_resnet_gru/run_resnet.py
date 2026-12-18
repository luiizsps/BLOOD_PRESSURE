"""
Replication of the DEEP model of ref. [20]: Slapničar G., Mlakar N., Luštrek M.,
"Blood pressure estimation from photoplethysmogram using a spectro-temporal deep
neural network", Sensors 19, 3420, 2019 (no personalisation).

Sources: the paper (§2.3.1, Fig. 6) and the authors' public Keras code
(github.com/gslapnicar/bp-estimation-mimic3, models/models.py,
raw_signals_deep_ResNet). Where they disagree, the paper text is followed.

  Input        5-s windows (625 samples at 125 Hz) of PPG, PPG', PPG''; each 10-s
               segment gives 2 non-overlapping windows. Pre-processing as in the
               paper: z-score → Butterworth band-pass 0.5–8 Hz (order 4) → Hampel.
  Per input    ResNet stack: 5 residual blocks [paper; code uses 4], each with 3 ×
               (Conv1D 'same', BN, ReLU), kernels 8/5/5 and filters 32, 64, 64, 64, 64
               [code], a 1×1-conv + BN shortcut, Add, AveragePooling(2, stride 1) [code].
               Spectro-temporal block: |STFT| in dB (DFT 64, hop 64 [code]),
               per-sample normalised, then GRU(64) [paper: "used in GRU"; size from
               the code's commented-out GRU(64)].
  Fusion       the 3 ResNet outputs are concatenated → GRU(65) [code]; the 3 spectral
               outputs are concatenated; both are concatenated → Dense(32, ReLU, L2 1e-3)
               → Dropout 0.25 → Dense(32, ReLU, L2) → Dropout 0.25 → Dense(2, ReLU) =
               [SBP, DBP] in mmHg.
  Training     RMSprop, lr 1e-4, inverse-time decay 1e-4 per step (the Keras-2
               `decay`), MAE loss [paper; code uses MSE], batch 256 (32 × 8 with gradient
               accumulation; 256 does not fit in the 2-GB GPU), ≤ 20 epochs,
               early stopping with patience 3 on the validation patients.
  Deviation    the output bias starts at the training means of SBP/DBP. With
               lr 1e-4 and raw-mmHg ReLU outputs, a zero bias could not reach about
               120 mmHg within 20 epochs.
  Not done     personalisation (fine-tuning on 20 % of each test subject's data):
               CNN-COIN is calibration-free.

Variants: ResNet_PPG_d1_d2 (paper's best, headline) and ResNet_PPG (raw PPG only).
3 seeds for the headline, 1 seed for the PPG-only variant.

Run:  env/bin/python -m related_works.ref20_slapnicar2019_resnet_gru.run_resnet
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from related_works.common.data import FS, load_dataset, verify_against_reference
from related_works.common.dl import predict, seed_summary, segment_mean, set_seed, setup_tf, train_keras
from related_works.common.evaluation import evaluate_and_save, save_json
from related_works.common.ppg import butter_bandpass, hampel, zscore

HERE = Path(__file__).resolve().parent
OUT = HERE / "results_resnet"
CACHE = HERE / "cache"
WIN = 625
SEEDS = [0, 1, 2]
VARIANTS = {"ResNet_PPG_d1_d2": (3, [0, 1, 2]), "ResNet_PPG": (1, [0])}   # n_inputs, seeds
HEADLINE = "ResNet_PPG_d1_d2"
BATCH = 32            # 2-GB GPU: 256 and 128 do not fit, 64 hits OOM in epoch 2 …
ACCUM = 8             # … so gradients are accumulated over 8 mini-batches = effective batch 256
MAX_EPOCHS, PATIENCE = 20, 3


def _z(v):
    s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0


def segment_windows(raw):
    x = hampel(butter_bandpass(zscore(raw.astype(float)), FS, 0.5, 8.0, order=4))
    d1 = np.gradient(x)
    d2 = np.gradient(d1)
    out = []
    for k in range(len(x) // WIN):
        sl = slice(k * WIN, (k + 1) * WIN)
        out.append(np.stack([_z(x[sl]), _z(d1[sl]), _z(d2[sl])], -1))
    return np.stack(out).astype(np.float32)


def load_windows(ds):
    CACHE.mkdir(exist_ok=True)
    f = CACHE / "resnet_windows.npy"
    if f.exists():
        X = np.load(f)
    else:
        print("  building 5-s windows …")
        X = np.concatenate(Parallel(n_jobs=4)(delayed(segment_windows)(p) for p in ds.ppg))
        np.save(f, X)
    per = X.shape[0] // len(ds)
    return X, np.repeat(np.arange(len(ds)), per)


def build_model(tf, n_inputs, y_mean):
    L, R = tf.keras.layers, tf.keras.regularizers.l2(1e-3)

    def res_block(x, filters):
        sc = x
        for j, k in enumerate((8, 5, 5)):
            x = L.Conv1D(filters, k, padding="same")(x)
            x = L.BatchNormalization()(x)
            if j < 2:
                x = L.Activation("relu")(x)
        if sc.shape[-1] != filters:
            sc = L.BatchNormalization()(L.Conv1D(filters, 1, padding="same")(sc))
        x = L.Activation("relu")(L.Add()([x, sc]))
        return L.AveragePooling1D(2, strides=1, padding="same")(x)

    def spectral(x):
        def spec(v):
            s = tf.abs(tf.signal.stft(v[..., 0], frame_length=64, frame_step=64, fft_length=64))
            db = 10.0 * tf.math.log(s * s + 1e-10) / tf.math.log(10.0)
            m, sd = tf.nn.moments(db, axes=[1, 2], keepdims=True)
            return (db - m) / tf.sqrt(sd + 1e-6)
        s = L.Lambda(spec, output_shape=(9, 33))(x)
        return L.GRU(64)(s)

    inp = L.Input((WIN, n_inputs))
    res_out, spec_out = [], []
    for c in range(n_inputs):
        xc = L.Lambda(lambda v, c=c: v[..., c:c + 1], output_shape=(WIN, 1))(inp)
        h = xc
        for f in (32, 64, 64, 64, 64):
            h = res_block(h, f)
        res_out.append(h)
        spec_out.append(spectral(xc))
    r = L.GRU(65)(L.Concatenate()(res_out) if n_inputs > 1 else res_out[0])
    s = L.Concatenate()(spec_out) if n_inputs > 1 else spec_out[0]
    x = L.Concatenate()([r, s])
    for _ in range(2):
        x = L.Dropout(0.25)(L.Dense(32, activation="relu", kernel_regularizer=R)(x))
    out = L.Dense(2, activation="relu", bias_initializer=tf.keras.initializers.Constant(y_mean))(x)
    return tf.keras.Model(inp, out)


def main():
    tf = setup_tf()
    ds = load_dataset()
    verify_against_reference(ds)
    X, wseg = load_windows(ds)
    split_w = ds.split[wseg]
    tr, va = split_w == "train", split_w == "val"
    Y = ds.labels[wseg].astype(np.float32)
    y_mean = Y[tr].mean(0)
    print(f"  windows: {len(X):,}  train {tr.sum():,}  val {va.sum():,}  batch {BATCH}")
    rows = []
    for cfg, (n_in, seeds) in VARIANTS.items():
        for seed in seeds:
            dirs = {t: OUT / t.lower() / cfg / f"seed{seed}" for t in ("SBP", "DBP")}
            done = all((d / "patient_metrics_summary.csv").exists() for d in dirs.values()) and \
                (dirs["SBP"] / "train_info.json").exists()
            if done:
                print(f"  ✓ {cfg} seed{seed} (cached)")
            else:
                print(f"\n  ▶ {cfg} | seed {seed}", flush=True)
                set_seed(seed)
                model = build_model(tf, n_in, y_mean)
                sched = tf.keras.optimizers.schedules.InverseTimeDecay(1e-4, decay_steps=1, decay_rate=1e-4)
                model.compile(optimizer=tf.keras.optimizers.RMSprop(sched, gradient_accumulation_steps=ACCUM),
                              loss="mae")
                Xi = X[..., :n_in]
                model, hist, secs = train_keras(model, Xi[tr], Y[tr], Xi[va], Y[va], batch_size=BATCH,
                                                max_epochs=MAX_EPOCHS, patience=PATIENCE,
                                                out_dir=dirs["SBP"], verbose=2)
                pw = predict(model, Xi, batch_size=128)
                for k, t in enumerate(("SBP", "DBP")):
                    p_seg = segment_mean(pw[:, k], wseg, len(ds))
                    evaluate_and_save({s: p_seg[ds.idx(s)] for s in ("train", "val", "test")}, ds, t.lower(),
                                      dirs[t], title=f"{cfg} seed{seed} ({t})")
                    hist.to_csv(dirs[t] / "history.csv")
                    model.save(dirs[t] / "model.keras")
                    save_json({"epochs": len(hist), "best_epoch": int(hist["val_loss"].idxmin()) + 1,
                               "seconds": secs, "batch": BATCH, "grad_accumulation": ACCUM, "n_params": model.count_params(),
                               "joint_model": "one network predicts SBP and DBP"},
                              dirs[t] / "train_info.json")
                print(f"    {len(hist)} epochs, {secs / 60:.1f} min", flush=True)
                tf.keras.backend.clear_session()
            for t, d in dirs.items():
                info = json.loads((d / "train_info.json").read_text())
                v = pd.read_csv(d / "patient_metrics_val.csv").iloc[0]
                te = pd.read_csv(d / "patient_metrics_test.csv").iloc[0]
                rows.append({"config": cfg, "target": t, "seed": seed, "n_params": info["n_params"],
                             "epochs": info["epochs"],
                             **{f"val_{k}": v[k] for k in ("MAE", "RMSE", "STD", "ME", "R2")},
                             **{f"test_{k}": te[k] for k in ("MAE", "RMSE", "STD", "ME", "R2")}})
            pd.DataFrame(rows).to_csv(OUT / "summary_per_seed.csv", index=False)

    agg = seed_summary(pd.DataFrame(rows), {"SBP": HEADLINE, "DBP": HEADLINE}, OUT,
                       "Slapničar et al. 2019 (ref 20), ResNet without personalisation", SEEDS)
    print("\n", agg.round(3).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
