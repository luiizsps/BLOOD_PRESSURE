"""
Shared Keras utilities for the deep-learning replications (refs [17] and [20]).

* GPU memory growth on, and few CPU threads (the classical runs may share the CPU).
* Per-window networks: windows are mapped back to their 10-s segment and the
  segment prediction is the mean of its window predictions. The usual
  per-patient evaluation (common.evaluation) then follows, unchanged.
* Early stopping monitors the **validation patients** only; the best-epoch
  weights are restored. The test split is never touched during training.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd


def setup_tf(threads: int = 2):
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except RuntimeError:
            pass
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(threads)
    return tf


def set_seed(seed: int):
    import tensorflow as tf
    import random
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def segment_mean(window_pred: np.ndarray, window_seg: np.ndarray, n_seg: int) -> np.ndarray:
    """Average window predictions per segment (window_seg = segment row index)."""
    s = np.bincount(window_seg, weights=window_pred, minlength=n_seg)
    c = np.bincount(window_seg, minlength=n_seg)
    out = np.full(n_seg, np.nan)
    out[c > 0] = s[c > 0] / c[c > 0]
    return out


def train_keras(model, X_tr, y_tr, X_va, y_va, *, batch_size: int, max_epochs: int, patience: int,
                out_dir: Path, verbose: int = 2):
    """Fit with early stopping on validation loss (best weights restored).
    Saves history.csv. Returns (model, history_df, seconds)."""
    import tensorflow as tf
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                           restore_best_weights=True)]
    t0 = time.time()
    h = model.fit(X_tr, y_tr, validation_data=(X_va, y_va), batch_size=batch_size, epochs=max_epochs,
                  callbacks=cb, verbose=verbose, shuffle=True)
    secs = time.time() - t0
    hist = pd.DataFrame(h.history)
    hist.index.name = "epoch"
    hist.to_csv(out_dir / "history.csv")
    return model, hist, secs


def predict(model, X, batch_size: int = 512) -> np.ndarray:
    return np.asarray(model.predict(X, batch_size=batch_size, verbose=0))


def seed_summary(per_seed: pd.DataFrame, headline: dict, out: Path, paper: str, seeds) -> pd.DataFrame:
    """Write summary_per_seed.csv, summary.csv (mean/SD over seeds) and headline.json
    (representative seed = median validation MAE of the headline config, chosen on val only)."""
    from related_works.common.evaluation import save_json
    out.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(out / "summary_per_seed.csv", index=False)
    cols = ["val_MAE", "test_MAE", "test_RMSE", "test_STD", "test_ME", "test_R2"]
    agg = per_seed.groupby(["config", "target"]).agg(
        n_params=("n_params", "first"), epochs_mean=("epochs", "mean"),
        **{f"{c}_mean": (c, "mean") for c in cols},
        **{f"{c}_sd": (c, "std") for c in cols if c != "test_RMSE"},
    ).reset_index()
    agg.to_csv(out / "summary.csv", index=False)
    rep = {}
    for target, cfg in headline.items():
        s = per_seed[(per_seed.config == cfg) & (per_seed.target == target)].sort_values("val_MAE")
        if len(s):
            rep[target] = int(s.iloc[len(s) // 2]["seed"])
    save_json({"headline": headline, "seeds": list(seeds), "representative_seed": rep, "paper": paper},
              out / "headline.json")
    return agg
