"""
Replication of ref. [22]: M. H. Chowdhury et al., "Estimating blood pressure from
the photoplethysmogram signal and demographic features using machine learning
techniques", Sensors 20 (2020) 3127 — on the PulseDB/VitalDB data and protocol of
the CNN-COIN paper.

Paper pipeline: 107 features → feature selection (literature features / all /
ReliefF / mRMR / CFS) → MATLAB Regression Learner; the two best model families,
Gaussian Process Regression (GPR) and ensemble trees, are reported before
(Table 10) and after (Table 11) Bayesian hyper-parameter optimisation (30
iterations, RMSE criterion).  Best: optimised GPR + ReliefF.

What is reproduced here
  Table 10 analogue ("presets"): for every feature set, GPR = best of the four
     Regression-Learner GPR presets (squared-exponential, Matérn 5/2,
     exponential, rational-quadratic; isotropic) and Ensemble = best of the two
     presets (boosted trees: LSBoost, 30 learners, lr 0.1, min leaf 8; bagged
     trees: 30 learners, min leaf 8); "best" = lowest validation RMSE.
  Table 11 analogue ("optimized"): for literature / all / ReliefF —
     GPR: search over kernel ∈ {SE, Matérn 3/2, Matérn 5/2, exponential, RQ}
          × {isotropic + standardize, isotropic raw, ARD + standardize}
          (15 configurations; the kernel scale(s) and noise σ are fitted by
          marginal likelihood, L-BFGS capped at 60 iterations);
     Ensemble: 30 random configurations of {method, #learners, learning rate,
          min leaf size, #predictors to sample} (same ranges as MATLAB).
  Selection criterion everywhere: patient-level validation RMSE (the paper's main
  criterion was RMSE); test patients are never used for any choice.

Feature-selection sizes: Table 9 of the paper is not separable per target, and
the authors kept "the features that produced the best results", so the number of
ReliefF / mRMR features k ∈ {5, 10, 15, 20, 30} is chosen on validation RMSE with
the SE-GPR preset; CFS uses its own stopping rule.  All selection is fitted on
the training patients only.

GPR scalability: kernel hyper-parameters are fitted on a random subset of the
training set (2000 segments; 800 for ARD kernels) and the final GPR
is then solved exactly on all 8391 training segments with those hyper-parameters
(MATLAB's fitrgp likewise estimates hyper-parameters on an active subset for
large n).

Run from the repo root:
    env/bin/python -m related_works.ref22_chowdhury2020_gpr.run
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import BaggingRegressor, GradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, RationalQuadratic, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from related_works.common.data import load_dataset, verify_against_reference
from related_works.common.evaluation import save_json
from related_works.common.feature_selection import cfs, mrmr, rrelieff
from related_works.common.modeling import ColumnSelector, run_config

from .features import FEATURE_NAMES, LITERATURE, extract

warnings.filterwarnings("ignore", category=ConvergenceWarning)
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CACHE = HERE / "cache"
K_GRID = [5, 10, 15, 20, 30]


ARD_SUBSET = 800            # training-subset size for ARD hyper-parameter fitting
LBFGS_MAXITER = 60          # cap on marginal-likelihood optimiser iterations


def _lbfgs_capped(obj_func, initial_theta, bounds):
    from scipy.optimize import minimize
    res = minimize(obj_func, initial_theta, method="L-BFGS-B", jac=True, bounds=bounds,
                   options={"maxiter": LBFGS_MAXITER})
    return res.x, res.fun


class SubsetGPR(BaseEstimator, RegressorMixin):
    """GPR whose kernel hyper-parameters are fitted on a random subset and which is
    then solved exactly on the full training set."""

    def __init__(self, kernel="SE", ard=False, n_sub=2000, seed=0):
        self.kernel, self.ard, self.n_sub, self.seed = kernel, ard, n_sub, seed

    def _kernel(self, d):
        ls = np.ones(d) if self.ard else 1.0
        base = {"SE": RBF(ls), "Matern32": Matern(ls, nu=1.5), "Matern52": Matern(ls, nu=2.5),
                "Exponential": Matern(ls, nu=0.5), "RQ": RationalQuadratic()}[self.kernel]
        if self.kernel == "RQ" and self.ard:            # sklearn RQ has no ARD → RQ on SE-ARD-scaled inputs
            base = RationalQuadratic() * RBF(ls)
        return ConstantKernel(1.0) * base + WhiteKernel(0.1)

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        d = X.shape[1]
        n_sub = min(self.n_sub, ARD_SUBSET) if self.ard else self.n_sub
        rng = np.random.default_rng(self.seed)
        sub = rng.choice(len(X), min(n_sub, len(X)), replace=False)
        g = GaussianProcessRegressor(self._kernel(d), normalize_y=True, n_restarts_optimizer=0,
                                     optimizer=_lbfgs_capped, random_state=self.seed).fit(X[sub], y[sub])
        self.kernel_ = g.kernel_
        self.gpr_ = GaussianProcessRegressor(self.kernel_, normalize_y=True, optimizer=None).fit(X, y)
        return self

    def predict(self, X):
        return self.gpr_.predict(np.asarray(X, float))

    def _n_params(self):
        return int(self.gpr_.X_train_.size + self.gpr_.alpha_.size + len(self.kernel_.theta) + 2)


def gpr_pipe(cols, kernel="SE", ard=False, standardize=True):
    scaler = StandardScaler() if standardize else FunctionTransformer()
    return make_pipeline(ColumnSelector(cols), SimpleImputer(strategy="median"), scaler,
                         SubsetGPR(kernel=kernel, ard=ard))


def ens_pipe(cols, method="LSBoost", n_learners=30, lr=0.1, min_leaf=8, max_features=None, seed=0):
    if method == "LSBoost":
        m = GradientBoostingRegressor(n_estimators=n_learners, learning_rate=lr, min_samples_leaf=min_leaf,
                                      max_leaf_nodes=21, max_features=max_features, random_state=seed)
    else:
        m = BaggingRegressor(DecisionTreeRegressor(min_samples_leaf=min_leaf, max_features=max_features),
                             n_estimators=n_learners, random_state=seed, n_jobs=-1)
    return make_pipeline(ColumnSelector(cols), SimpleImputer(strategy="median"), m)


def load_features(ds):
    CACHE.mkdir(exist_ok=True)
    f = CACHE / "features.csv.gz"
    if f.exists():
        return pd.read_csv(f)
    print("  extracting Chowdhury-2020 features …")
    t = time.time()
    df = extract(ds.ppg, ds.demo, ds.fs)
    df.to_csv(f, index=False)
    print(f"  done in {time.time() - t:.0f}s")
    return df


def pick(rows):
    return min(rows, key=lambda r: r["val_RMSE"])


def main():
    ds = load_dataset()
    verify_against_reference(ds)
    feats = load_features(ds)
    X = feats[FEATURE_NAMES].to_numpy(float)
    print(f"  segments without any valid cycle: {(feats.n_valid_cycles == 0).mean():.2%}")
    tr = ds.idx("train")
    lit_idx = np.array([FEATURE_NAMES.index(f) for f in LITERATURE])

    all_rows, selections = [], {}

    def run(name, est, target, extra, save=True):
        r = run_config(name, est, X, ds, target, OUT, extra=extra, save_model=save, verbose=False)
        r["val_RMSE"] = pd.read_csv(OUT / target / name / "patient_metrics_val.csv")["RMSE"].iloc[0]
        return r

    for target in ("sbp", "dbp"):
        y = ds.y(target)
        t0 = time.time()
        rel_rank = np.argsort(rrelieff(X[tr], y[tr], k=10))[::-1]
        mrmr_rank = mrmr(X[tr], y[tr], n_features=max(K_GRID))
        sets = {"literature": lit_idx, "all": np.arange(X.shape[1]), "CFS": cfs(X[tr], y[tr])}
        for fs_name, rank in (("ReliefF", rel_rank), ("mRMR", mrmr_rank)):
            cand = [run(f"_ksel/{fs_name}_k{k}", gpr_pipe(rank[:k]), target, {}, save=False) for k in K_GRID]
            best_k = K_GRID[int(np.argmin([c["val_RMSE"] for c in cand]))]
            sets[fs_name] = rank[:best_k]
            print(f"  {target.upper()} {fs_name}: k={best_k}  (val RMSE per k: "
                  f"{[round(c['val_RMSE'], 2) for c in cand]})")
        selections[target] = {k: [FEATURE_NAMES[i] for i in v] for k, v in sets.items() if k != "all"}
        print(f"  {target.upper()} CFS selected {len(sets['CFS'])}: {selections[target]['CFS']}")
        print(f"  feature selection: {time.time() - t0:.0f}s")

        # ---- Table 10 analogue: presets --------------------------------------
        for fs_name, cols in sets.items():
            g = [run(f"_presets/GPR_{fs_name}_{k}", gpr_pipe(cols, k), target, {}, save=False)
                 for k in ("SE", "Matern52", "Exponential", "RQ")]
            gb = pick(g)
            kern = gb["config"].rsplit("_", 1)[1]
            all_rows.append(run(f"GPR_{fs_name}_presets", gpr_pipe(cols, kern), target,
                                dict(model="GPR", features=fs_name, setting="presets", params=f"kernel={kern}")))
            e = [run(f"_presets/ENS_{fs_name}_{m}", ens_pipe(cols, m, 30, 0.1, 8), target, {}, save=False)
                 for m in ("LSBoost", "Bag")]
            m = pick(e)["config"].rsplit("_", 1)[1]
            all_rows.append(run(f"Ensemble_{fs_name}_presets", ens_pipe(cols, m, 30, 0.1, 8), target,
                                dict(model="Ensemble", features=fs_name, setting="presets", params=f"method={m}")))
            for r in all_rows[-2:]:
                print(f"    {r['config']:28s} val RMSE={r['val_RMSE']:6.2f} MAE={r['val_MAE']:6.2f} | "
                      f"test MAE={r['test_MAE']:6.2f} STD={r['test_STD']:6.2f} R={r['test_R']:.3f}")
            pd.DataFrame(all_rows).to_csv(OUT / "summary.csv", index=False)

        # ---- Table 11 analogue: optimised -------------------------------------
        rng = np.random.default_rng(0)
        for fs_name in ("literature", "all", "ReliefF"):
            cols = sets[fs_name]
            t0 = time.time()
            cand = []
            for kern in ("SE", "Matern32", "Matern52", "Exponential", "RQ"):
                # ARD learns one length-scale per feature, so standardize=no is redundant for it
                for ard, std in ((False, True), (False, False), (True, True)):
                    r = run(f"_opt/GPR_{fs_name}", gpr_pipe(cols, kern, ard, std), target, {}, save=False)
                    cand.append((r["val_RMSE"], dict(kernel=kern, ard=ard, standardize=std)))
            best = min(cand, key=lambda c: c[0])[1]
            all_rows.append(run(f"GPR_{fs_name}_optimized", gpr_pipe(cols, **best), target,
                                dict(model="GPR", features=fs_name, setting="optimized", params=str(best))))
            cand = []
            for _ in range(30):
                p = dict(method=str(rng.choice(["LSBoost", "Bag"])),
                         n_learners=int(np.exp(rng.uniform(np.log(10), np.log(500)))),
                         lr=float(np.exp(rng.uniform(np.log(1e-3), np.log(1.0)))),
                         min_leaf=int(np.exp(rng.uniform(0, np.log(len(tr) / 2)))),
                         max_features=int(rng.integers(1, len(cols) + 1)))
                r = run(f"_opt/ENS_{fs_name}", ens_pipe(cols, **p), target, {}, save=False)
                cand.append((r["val_RMSE"], p))
            best = min(cand, key=lambda c: c[0])[1]
            all_rows.append(run(f"Ensemble_{fs_name}_optimized", ens_pipe(cols, **best), target,
                                dict(model="Ensemble", features=fs_name, setting="optimized", params=str(best))))
            for r in all_rows[-2:]:
                print(f"    {r['config']:28s} val RMSE={r['val_RMSE']:6.2f} MAE={r['val_MAE']:6.2f} | "
                      f"test MAE={r['test_MAE']:6.2f} STD={r['test_STD']:6.2f} R={r['test_R']:.3f}  {r['params']}")
            print(f"    ({time.time() - t0:.0f}s)")
            pd.DataFrame(all_rows).to_csv(OUT / "summary.csv", index=False)

    pd.DataFrame(all_rows).to_csv(OUT / "summary.csv", index=False)
    save_json(selections, OUT / "selected_features.json")
    save_json({"headline": "GPR_ReliefF_optimized", "paper": "Chowdhury et al. 2020 (ref 22)"},
              OUT / "headline.json")
    import shutil
    for t in ("sbp", "dbp"):
        for d in ("_ksel", "_presets", "_opt"):
            shutil.rmtree(OUT / t / d, ignore_errors=True)


if __name__ == "__main__":
    main()
