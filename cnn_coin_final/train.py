"""
Train (or reload) the final CNN-COIN models — SBP and DBP (random seed 42).

A run whose folder already holds train_info.json is not retrained (the folders
shipped in models/ are the runs used in the article). Pass --force to retrain.

Per target, models/<target>/seed42/ holds
  model.weights.h5           Keras weights (rebuild with experiments.cnn_coin.build)
  history.csv                per-epoch loss / MAE / learning rate
  pred_all.npy               segment predictions for the whole dataset (dataset order)
  *metrics*.csv, standards.csv, patient_predictions_test.csv, train_info.json
and models/<target>/preprocessing.json holds the feature columns, training
medians and MinMax ranges needed for inference (see predict.py).

Run:  env/bin/python -m cnn_coin_final.train [--force]
"""
from __future__ import annotations

import json
import shutil
import sys

import numpy as np
import pandas as pd

from cnn_coin_final.pipeline import MODELS, SEED, TARGETS, load_inputs
from experiments.common import feature_table, get_dataset, row_from_dir


def main(force: bool = False):
    from experiments.cnn_coin import scale_features, train_eval
    from related_works.common.dl import setup_tf
    setup_tf(4)
    ds = get_dataset()
    df = feature_table(ds)
    rows = []
    for target in TARGETS:
        _, X_ppg, X_feat, prep = load_inputs(target, ds, df)
        # sanity: identical to the scaler used during the experiments (NaN→median, MinMax on train)
        F_raw = df[prep["columns"]].to_numpy(float)
        F_med = np.where(np.isnan(F_raw), np.asarray(prep["median"]), F_raw)
        assert np.allclose(scale_features(F_med, ds), X_feat, atol=1e-5)
        (MODELS / target).mkdir(parents=True, exist_ok=True)
        (MODELS / target / "preprocessing.json").write_text(json.dumps(prep, indent=2))
        for seed in (SEED,):
            d = MODELS / target / f"seed{seed}"
            if force and d.exists():
                shutil.rmtree(d)
            info = train_eval(ds, target, X_ppg, X_feat, seed, d, title=f"CNN-COIN final seed{seed}")
            r = row_from_dir(d, {"target": target.upper(), "seed": seed, "n_params": info["n_params"],
                                 "epochs": info["epochs"], "best_epoch": info.get("best_epoch")})
            rows.append(r)
            print(f"  {target.upper()} seed{seed:<3d} val MAE {r['val_MAE']:.2f}  test MAE {r['test_MAE']:.2f}"
                  f"  STD {r['test_STD']:.2f}  ME {r['test_ME']:+.2f}  R2 {r['test_R2']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(MODELS / "summary.csv", index=False)


if __name__ == "__main__":
    main(force="--force" in sys.argv)
