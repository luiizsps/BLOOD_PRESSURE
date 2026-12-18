"""
Replication of ref. [21]: A. Nishan et al., "A continuous cuffless blood pressure
measurement from optimal PPG characteristic features using machine learning
algorithms", Heliyon 10 (2024) e27779 — on the PulseDB/VitalDB data and protocol
of the CNN-COIN paper.

Paper pipeline: 46 PPG features (+ age, gender) → feature selection (all / CFS /
ReliefF) → SVR, RFR, DTR, KNR.  Best reported: SVR + ReliefF.

Two hyper-parameter settings are reported for every (feature set × model):
  paper  : the values of the paper's Table 5 (SVR C=100, ε=0.1, RBF; RFR 150
           trees, MAE criterion, depth 13; DTR MAE criterion, depth 12, min leaf 17,
           min split 5; KNR k=51, leaf size 45, Euclidean)
  tuned  : the paper's procedure (grid search) re-applied to our data — the grid
           point with the lowest patient-level validation MAE is kept (the paper
           used 10-fold CV on its 125 subjects; here the CNN-COIN validation
           patients play that role, so the test patients are never touched).

Feature selection is fitted on the TRAINING patients only (subset sizes as in the
paper: CFS 15 for SBP / 16 for DBP, ReliefF 15 / 15).  Inputs are median-imputed
and standardised (fit on train) — required by SVR/KNR, not specified in the paper.

Headline (paper's best pipeline): SVR + ReliefF, tuned.

Run from the repo root:
    env/bin/python -m related_works.ref21_nishan2024_svr.run
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from related_works.common.data import load_dataset, verify_against_reference
from related_works.common.evaluation import save_json
from related_works.common.feature_selection import cfs, rrelieff
from related_works.common.modeling import ColumnSelector, run_config

from .features import FEATURE_NAMES, extract

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CACHE = HERE / "cache"
N_SELECT = {"CFS": {"sbp": 15, "dbp": 16}, "ReliefF": {"sbp": 15, "dbp": 15}}

PAPER = {
    "SVR": dict(C=100, epsilon=0.1, kernel="rbf"),
    "RFR": dict(n_estimators=150, criterion="absolute_error", max_depth=13),
    "DTR": dict(criterion="absolute_error", min_samples_leaf=17, max_depth=12, min_samples_split=5),
    "KNR": dict(n_neighbors=51, leaf_size=45, metric="euclidean"),
}
GRID = {
    "SVR": dict(C=[1, 10, 100], epsilon=[0.1, 2.0], gamma=["scale", 0.02], kernel=["rbf"]),
    "RFR": dict(n_estimators=[150], criterion=["absolute_error"], max_depth=[8, 13],
                max_features=[0.33]),                       # kept small: MAE-criterion forests are slow
    "DTR": dict(criterion=["absolute_error"], max_depth=[4, 8, 12], min_samples_leaf=[17, 60, 150],
                min_samples_split=[5]),
    "KNR": dict(n_neighbors=[11, 25, 51, 101, 201], leaf_size=[45], metric=["euclidean"]),
}
MODELS = {"SVR": SVR, "RFR": RandomForestRegressor, "DTR": DecisionTreeRegressor, "KNR": KNeighborsRegressor}


def make(model, params, cols):
    p = dict(params)
    if model in ("RFR", "DTR"):
        p["random_state"] = 0
    if model == "RFR":
        p["n_jobs"] = -1
    return make_pipeline(ColumnSelector(cols), SimpleImputer(strategy="median"), StandardScaler(),
                         MODELS[model](**p))


def load_features(ds):
    CACHE.mkdir(exist_ok=True)
    f = CACHE / "features.csv.gz"
    if f.exists():
        return pd.read_csv(f)
    print("  extracting Nishan features …")
    df = extract(ds.ppg, ds.demo, ds.fs)
    df.to_csv(f, index=False)
    return df


def main():
    ds = load_dataset()
    verify_against_reference(ds)
    feats = load_features(ds)
    print(f"  fallback (no Algorithm-1-valid cycle): {feats['fallback_cycle'].mean():.1%} of segments")
    print(f"  NaN fraction (max over features): {feats[FEATURE_NAMES].isna().mean().max():.2%}")
    X = feats[FEATURE_NAMES].to_numpy(dtype=float)
    tr = ds.idx("train")

    rows, selections = [], {}
    for target in ("sbp", "dbp"):
        y = ds.y(target)
        rel_w = rrelieff(X[tr], y[tr], k=10)
        sets = {
            "all": np.arange(X.shape[1]),
            "CFS": cfs(X[tr], y[tr], n_features=N_SELECT["CFS"][target]),
            "ReliefF": np.argsort(rel_w)[::-1][:N_SELECT["ReliefF"][target]],
        }
        selections[target] = {k: [FEATURE_NAMES[i] for i in v] for k, v in sets.items() if k != "all"}
        selections[target]["ReliefF_weights"] = dict(zip(FEATURE_NAMES, rel_w.round(5).tolist()))
        print(f"\n  {target.upper()} CFS    : {selections[target]['CFS']}")
        print(f"  {target.upper()} ReliefF: {selections[target]['ReliefF']}")

        for fs_name, cols in sets.items():
            for model in MODELS:
                # paper hyper-parameters
                rows.append(run_config(f"{model}_{fs_name}_paper", make(model, PAPER[model], cols), X, ds,
                                       target, OUT, extra=dict(model=model, features=fs_name,
                                                               setting="paper", params=str(PAPER[model])),
                                       verbose=False))
                # grid search on validation
                keys, vals = zip(*GRID[model].items())
                best = None
                for combo in itertools.product(*vals):
                    params = dict(zip(keys, combo))
                    r = run_config(f"_grid/{model}_{fs_name}", make(model, params, cols), X, ds, target,
                                   OUT, save_model=False, verbose=False)
                    if best is None or r["val_MAE"] < best[0]:
                        best = (r["val_MAE"], params)
                rows.append(run_config(f"{model}_{fs_name}_tuned", make(model, best[1], cols), X, ds,
                                       target, OUT, extra=dict(model=model, features=fs_name,
                                                               setting="tuned", params=str(best[1])),
                                       verbose=False))
                for r in rows[-2:]:
                    print(f"    {r['config']:22s} val MAE={r['val_MAE']:6.2f}  test MAE={r['test_MAE']:6.2f} "
                          f"STD={r['test_STD']:6.2f}  R2={r['test_R2']:+.3f}  {r['params']}")
            pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)   # checkpoint

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False)
    save_json(selections, OUT / "selected_features.json")
    save_json({"headline": "SVR_ReliefF_tuned", "paper": "Nishan et al. 2024 (ref 21)"}, OUT / "headline.json")
    import shutil
    shutil.rmtree(OUT / "sbp" / "_grid", ignore_errors=True)
    shutil.rmtree(OUT / "dbp" / "_grid", ignore_errors=True)


if __name__ == "__main__":
    main()
