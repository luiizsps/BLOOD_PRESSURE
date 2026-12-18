"""
Partial replication of ref. [20]: G. Slapničar, N. Mlakar and M. Luštrek, "Blood
pressure estimation from photoplethysmogram using a spectro-temporal deep neural
network", Sensors 19 (2019) 3420 — on the PulseDB/VitalDB data and protocol of the
CNN-COIN paper.

NOT replicated: the spectro-temporal ResNet + GRU (deep learning — out of scope).
Its reported 9.43 / 6.88 mmHg also relies on personalisation (20 % of each test
subject's data used for fine-tuning), i.e. it is not calibration-free.

Replicated: the two non-deep baselines of the paper's Table 2 (LOSO, no
personalisation), which the authors report alongside the ResNet:
  Dummy         always predicts the training mean
  RF_features   scikit-learn RandomForestRegressor with default settings
                (100 trees) on the 28 per-cycle features of Table 1; every cycle
                is one instance labelled with its segment's SBP/DBP.
Adaptation: LOSO → the CNN-COIN train/test patient split (also subject-
independent); cycle predictions are averaged per segment, then per patient.
Segments where no cycle could be segmented receive the training mean.

Run from the repo root:
    env/bin/python -m related_works.ref20_slapnicar2019_resnet_gru.run
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from related_works.common.data import load_dataset, verify_against_reference
from related_works.common.evaluation import evaluate_and_save, save_json
from related_works.common.modeling import count_parameters

from .features import FEATURE_NAMES, extract

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CACHE = HERE / "cache"


def main():
    ds = load_dataset()
    verify_against_reference(ds)
    CACHE.mkdir(exist_ok=True)
    f = CACHE / "cycle_features.csv.gz"
    if f.exists():
        cyc = pd.read_csv(f)
    else:
        t = time.time()
        cyc = extract(ds.ppg, ds.fs)
        cyc.to_csv(f, index=False)
        print(f"  extracted {len(cyc)} cycles in {time.time() - t:.0f}s")
    seg = cyc["segment"].to_numpy()
    Xc = cyc[FEATURE_NAMES].to_numpy(float)
    Xc = np.where(np.isfinite(Xc), Xc, np.nan)
    med = np.nanmedian(Xc[np.isin(seg, ds.idx("train"))], axis=0)
    Xc = np.where(np.isnan(Xc), med, Xc)                       # median imputation (train medians)
    n_cyc = np.bincount(seg, minlength=len(ds))
    print(f"  cycles per segment: median {np.median(n_cyc):.0f}, segments without cycles: {(n_cyc == 0).sum()}")

    split_of_cycle = ds.split[seg]
    rows = []
    for target in ("sbp", "dbp"):
        y = ds.y(target)
        y_mean = float(y[ds.idx("train")].mean())

        # Dummy (mean of training)
        preds = {s: np.full(len(ds.idx(s)), y_mean) for s in ("train", "val", "test")}
        m = evaluate_and_save(preds, ds, target, OUT / target / "Dummy", title=f"Dummy ({target.upper()})")
        rows.append(dict(config="Dummy", target=target.upper(), n_params=1,
                         **{f"test_{k}": m[k] for k in ("MAE", "RMSE", "STD", "ME", "R2", "R")}))

        # Random forest on per-cycle features
        trc = split_of_cycle == "train"
        t = time.time()
        rf = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=-1).fit(Xc[trc], y[seg[trc]])
        secs = time.time() - t
        pc = rf.predict(Xc)
        seg_pred = np.full(len(ds), y_mean)
        sums = np.bincount(seg, weights=pc, minlength=len(ds))
        has = n_cyc > 0
        seg_pred[has] = sums[has] / n_cyc[has]
        preds = {s: seg_pred[ds.idx(s)] for s in ("train", "val", "test")}
        d = OUT / target / "RF_features"
        m = evaluate_and_save(preds, ds, target, d, title=f"RF per-cycle features ({target.upper()})")
        joblib.dump({"rf": rf, "train_medians": med, "features": FEATURE_NAMES}, d / "model.joblib", compress=3)
        rows.append(dict(config="RF_features", target=target.upper(), n_params=count_parameters(rf),
                         fit_seconds=round(secs, 1),
                         **{f"test_{k}": m[k] for k in ("MAE", "RMSE", "STD", "ME", "R2", "R")}))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False)
    save_json({"headline": "RF_features", "paper": "Slapničar et al. 2019 (ref 20) — classical baseline"},
              OUT / "headline.json")
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
