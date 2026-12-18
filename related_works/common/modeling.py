"""
Helpers shared by the replication scripts: fit a model on the training split,
predict every split, save the fitted model (joblib) and the CNN-COIN-style
metric files, and count the model's stored parameters (for the "Parameters"
column of the comparison table in the paper).
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline

from .evaluation import evaluate_and_save


def count_parameters(est) -> int:
    """Number of numeric values the fitted model needs at inference time
    (weights, thresholds, stored support vectors / training points, …).
    Pre-processing steps (imputer medians, scaler statistics) are included."""
    if isinstance(est, Pipeline):
        return int(sum(count_parameters(s) for _, s in est.steps))
    name = type(est).__name__
    if hasattr(est, "_n_params"):
        return int(est._n_params())
    if name in ("SimpleImputer",):
        return int(len(est.statistics_))
    if name in ("StandardScaler",):
        return int(2 * len(est.scale_))
    if name in ("MinMaxScaler",):
        return int(2 * len(est.scale_))
    if name in ("LinearRegression", "Ridge"):
        return int(np.size(est.coef_) + np.size(est.intercept_))
    if name == "SVR":
        return int(est.support_vectors_.size + est.dual_coef_.size + 1)
    if name == "KNeighborsRegressor":
        return int(est._fit_X.size + np.size(est._y))
    if name in ("DecisionTreeRegressor",):
        t = est.tree_
        return int(2 * (t.node_count - t.n_leaves) + t.n_leaves)
    if name in ("RandomForestRegressor", "BaggingRegressor", "ExtraTreesRegressor"):
        return int(sum(count_parameters(e) for e in est.estimators_))
    if name == "GradientBoostingRegressor":
        return int(sum(count_parameters(e) for e in est.estimators_.ravel()) + 1)
    if name == "GaussianProcessRegressor":
        return int(est.X_train_.size + est.alpha_.size + len(est.kernel_.theta) + 2)
    if name == "MLPRegressor":
        return int(sum(w.size for w in est.coefs_) + sum(b.size for b in est.intercepts_))
    if name == "DummyRegressor":
        return 1
    if name == "TransformedTargetRegressor":
        return count_parameters(est.regressor_) + 2
    if name in ("ColumnSelector", "FunctionTransformer"):
        return 0
    raise ValueError(f"don't know how to count parameters of {name}")


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Keeps the selected feature indices inside the saved pipeline."""

    def __init__(self, cols=()):
        self.cols = cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X)[:, np.asarray(self.cols, dtype=int)]


def fit_predict(est, X, y, ds):
    """Fit on train rows, return (fitted, {split: predictions}, seconds)."""
    tr = ds.idx("train")
    t0 = time.time()
    m = clone(est).fit(X[tr], y[tr])
    secs = time.time() - t0
    preds = {s: m.predict(X[ds.idx(s)]) for s in ("train", "val", "test")}
    return m, preds, secs


def run_config(name: str, est, X, ds, target: str, out_root: Path, extra: dict | None = None,
               save_model: bool = True, verbose: bool = True) -> dict:
    """Fit + evaluate + save one configuration. Returns a summary row."""
    y = ds.y(target)
    if verbose:
        print(f"  ▶ {target.upper()} | {name}")
    model, preds, secs = fit_predict(est, X, y, ds)
    out_dir = Path(out_root) / target / name
    test_pat = evaluate_and_save(preds, ds, target, out_dir, title=f"{name} ({target.upper()})",
                                 verbose=verbose)
    val_pat = pd.read_csv(out_dir / "patient_metrics_val.csv").iloc[0].to_dict()
    if save_model:
        joblib.dump(model, out_dir / "model.joblib", compress=3)
    row = {"config": name, "target": target.upper(), "n_params": count_parameters(model),
           "fit_seconds": round(secs, 2),
           **{f"val_{k}": val_pat[k] for k in ("MAE", "RMSE", "STD", "ME", "R2")},
           **{f"test_{k}": test_pat[k] for k in ("MAE", "RMSE", "STD", "ME", "R2", "R")}}
    if extra:
        row.update(extra)
    return row
