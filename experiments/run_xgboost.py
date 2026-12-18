"""
XGBoost experiments (CPU), SBP and DBP.

Feature sets
  morph_demo      the 12 hand-crafted CNN-COIN inputs (7 morph + 5 demo), no PPG waveform
  morph           7 morph only (no demographics)
  all             morph + demo + all related-work features (Chowdhury [22] 107, Nishan [21] 46,
                  Samimi [24] IBI 12) ≈ 170 features
  all_no_demo     the same without demographics and without any feature built from them

Tuning: 40 random configurations; each is trained on the training patients with early
stopping on the validation segments, and the configuration with the lowest
patient-level validation MAE is kept. The test set is never used for any choice.

Run:  env/bin/python -m experiments.run_xgboost
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import xgboost as xgb

from experiments.common import RESULTS, columns, feature_table, get_dataset, row_from_dir
from related_works.common.evaluation import aggregate_by_patient, compute_metrics, evaluate_and_save, save_json

OUT = RESULTS / "xgboost"
N_SEARCH = 40
SETS = {
    "morph_demo": (["morph", "demo"], True),
    "morph": (["morph"], False),
    "all": (["morph", "demo", "chowdhury", "nishan", "ibi"], True),
    "all_no_demo": (["morph", "chowdhury", "nishan", "ibi"], False),
}


def sample_params(rng):
    return {
        "max_depth": int(rng.choice([2, 3, 4, 5, 6, 8])),
        "learning_rate": float(10 ** rng.uniform(-2.3, -0.8)),
        "min_child_weight": float(10 ** rng.uniform(0, 2.3)),
        "subsample": float(rng.uniform(0.5, 1.0)),
        "colsample_bytree": float(rng.uniform(0.3, 1.0)),
        "reg_lambda": float(10 ** rng.uniform(-1, 2)),
        "reg_alpha": float(10 ** rng.uniform(-3, 1)),
        "objective": str(rng.choice(["reg:squarederror", "reg:pseudohubererror", "reg:absoluteerror"])),
    }


def fit(params, X, y, tr, va, seed=0):
    p = dict(params)
    extra = {"huber_slope": 10.0} if p["objective"] == "reg:pseudohubererror" else {}
    m = xgb.XGBRegressor(n_estimators=3000, early_stopping_rounds=100, tree_method="hist", n_jobs=4,
                         random_state=seed, base_score=float(np.mean(y[tr])), **p, **extra)
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    return m


def n_params(m) -> int:
    """Stored values: one split threshold (+feature id) per internal node, one value per leaf."""
    df = m.get_booster().trees_to_dataframe()
    leaves = (df.Feature == "Leaf").sum()
    return int(2 * (len(df) - leaves) + leaves)


def main():
    ds = get_dataset()
    df = feature_table(ds)
    tr, va = ds.idx("train"), ds.idx("val")
    rows = []
    for name, (sources, demo) in SETS.items():
        cols = columns(df, sources, demographics=demo)
        X = df[cols].to_numpy(np.float32)                      # XGBoost handles NaN natively
        for target in ("sbp", "dbp"):
            y = ds.y(target)
            d = OUT / target / name
            if not (d / "patient_metrics_summary.csv").exists():
                t0 = time.time()
                rng = np.random.default_rng(0)
                trials = []
                for k in range(N_SEARCH):
                    p = sample_params(rng)
                    m = fit(p, X, y, tr, va)
                    _, mt, mp, _ = aggregate_by_patient(y[va], m.predict(X[va]), ds.subject_id[va])
                    trials.append({**p, "trial": k, "best_iteration": int(m.best_iteration),
                                   "val_patient_MAE": compute_metrics(mt, mp)["MAE"]})
                trials = pd.DataFrame(trials).sort_values("val_patient_MAE")
                d.mkdir(parents=True, exist_ok=True)
                trials.to_csv(d / "search.csv", index=False)
                best = {k: v for k, v in trials.iloc[0].to_dict().items()
                        if k not in ("trial", "best_iteration", "val_patient_MAE")}
                best["max_depth"] = int(best["max_depth"])
                m = fit(best, X, y, tr, va)
                pred = m.predict(X)
                evaluate_and_save({s: pred[ds.idx(s)] for s in ("train", "val", "test")}, ds, target, d,
                                  title=f"XGBoost {name} ({target.upper()})", verbose=False)
                np.save(d / "pred_all.npy", pred.astype(np.float32))
                m.save_model(d / "model.json")
                imp = pd.Series(m.feature_importances_, index=cols).sort_values(ascending=False)
                imp.rename("gain_importance").to_csv(d / "feature_importance.csv")
                save_json({"params": best, "n_trees": int(m.best_iteration) + 1, "n_params": n_params(m),
                           "n_features": len(cols), "seconds": time.time() - t0}, d / "train_info.json")
            info = json.loads((d / "train_info.json").read_text())
            r = row_from_dir(d, {"config": name, "target": target.upper(), "n_params": info["n_params"],
                                 "features": info["n_features"]})
            rows.append(r)
            print(f"  {target.upper()} {name:12s} ({info['n_features']:3d} feats)  val MAE {r['val_MAE']:6.2f}  "
                  f"test MAE {r['test_MAE']:6.2f}  STD {r['test_STD']:6.2f}  R2 {r['test_R2']:+.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)


if __name__ == "__main__":
    main()
