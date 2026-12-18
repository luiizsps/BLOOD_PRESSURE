"""
Replication of ref. [24]: H. Samimi and H. R. Dajani, "A PPG-based calibration-free
cuffless blood pressure estimation method using cardiovascular dynamics",
Sensors 23 (2023) 4145 — on the PulseDB/VitalDB data and protocol of the CNN-COIN paper.

Proposed model (paper Fig. 10, §3.3), reproduced here:
  stage 1  morphology sub-network: 7 mPTP morphology features → 3 sigmoid hidden
           layers (70, 100, 150) → linear outputs [SBP, DBP]
  stage 2  one sub-network per target: 7 IBI-dynamics features + the stage-1
           estimate of that target → 1 sigmoid hidden layer (10) → linear output.
           IBIs of PPG peaks are used for SBP, IBIs of troughs for DBP.
           Trained with Bayesian-regularisation back-propagation in MATLAB →
           approximated here by an L2-regularised MLP (L-BFGS) whose penalty is
           chosen on the validation split.

These are small fully-connected networks on tabular features (~23 k parameters,
seconds of CPU time with scikit-learn), not waveform deep-learning models.

Also reported (paper Table 5 analogues):
  morph_MLP    stage 1 alone  ("PPG morphology using feedforward deep NN model")
  IBI_ANN      IBI features → 10 sigmoid → linear ("PPG IBI")
  cascade      full proposed model  ← headline

Protocol adaptations (see README): train / val / test patient split of the CNN-COIN
paper instead of leave-one-patient-out; stage-1 estimates used to train stage 2
are out-of-fold (5-fold GroupKFold by patient) to avoid feeding the second stage
in-sample (over-fitted) estimates; 5 random seeds, mean ± SD reported; inputs
scaled to [-1, 1] and targets standardised (MATLAB mapminmax / mapstd default).

Run from the repo root:
    env/bin/python -m related_works.ref24_samimi2023_ann.run
"""

from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from related_works.common.data import load_dataset, verify_against_reference
from related_works.common.evaluation import evaluate_and_save, save_json
from related_works.common.modeling import count_parameters

from .features import IBI_FEATURES, extract

warnings.filterwarnings("ignore", category=ConvergenceWarning)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CACHE = HERE / "cache"
SEEDS = [0, 1, 2, 3, 4]
ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
TCOL = {"sbp": 0, "dbp": 1}
IBI_SOURCE = {"sbp": "peak", "dbp": "trough"}


def morph_net(seed):
    mlp = MLPRegressor(hidden_layer_sizes=(70, 100, 150), activation="logistic", solver="adam",
                       learning_rate_init=1e-3, max_iter=2000, early_stopping=True,
                       validation_fraction=0.15, n_iter_no_change=30, random_state=seed)
    return make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler((-1, 1)),
                         TransformedTargetRegressor(mlp, transformer=StandardScaler()))


def small_net(seed, alpha):
    mlp = MLPRegressor(hidden_layer_sizes=(10,), activation="logistic", solver="lbfgs",
                       alpha=alpha, max_iter=3000, random_state=seed)
    return make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler((-1, 1)),
                         TransformedTargetRegressor(mlp, transformer=StandardScaler()))


def load_features(ds):
    CACHE.mkdir(exist_ok=True)
    f = CACHE / "ibi_features.csv.gz"
    if f.exists():
        return pd.read_csv(f)
    print("  extracting IBI features …")
    df = extract(ds.ppg, ds.fs)
    df.to_csv(f, index=False)
    return df


def val_mae_patient(pred, ds, target):
    v = ds.idx("val")
    df = pd.DataFrame({"p": ds.subject_id[v], "t": ds.y(target)[v], "y": pred})
    g = df.groupby("p").mean()
    return float(np.mean(np.abs(g.y - g.t)))


def main():
    ds = load_dataset()
    verify_against_reference(ds)
    ibi = load_features(ds)
    M = ds.morph                                     # (N, 7) mPTP features (CNN-COIN inputs)
    Y = ds.labels                                    # (N, 2)
    tr, va, te = ds.idx("train"), ds.idx("val"), ds.idx("test")
    splits = {"train": tr, "val": va, "test": te}

    fail = ibi.isna().mean().round(4).to_dict()
    print("  NaN fraction per IBI feature:", fail)

    rows = []
    for seed in SEEDS:
        print(f"\n═══ seed {seed} ═══")
        # ---- stage 1: morphology sub-network (both targets) -----------------
        s1 = morph_net(seed).fit(M[tr], Y[tr])
        s1_pred = {s: s1.predict(M[i]) for s, i in splits.items()}
        oof = np.zeros((len(tr), 2))
        for k, (a, b) in enumerate(GroupKFold(5).split(M[tr], groups=ds.subject_id[tr])):
            oof[b] = morph_net(seed).fit(M[tr][a], Y[tr][a]).predict(M[tr][b])

        for target in ("sbp", "dbp"):
            c = TCOL[target]
            icols = [f"{IBI_SOURCE[target]}_{f}" for f in IBI_FEATURES]
            Xi = ibi[icols].to_numpy()

            # (a) morph_MLP — stage 1 alone
            preds = {s: s1_pred[s][:, c] for s in splits}
            d = OUT / target / "morph_MLP" / f"seed{seed}"
            m = evaluate_and_save(preds, ds, target, d, title=f"Samimi morph MLP ({target.upper()})",
                                  verbose=False)
            joblib.dump(s1, d / "model.joblib", compress=3)
            rows.append(dict(config="morph_MLP", target=target.upper(), seed=seed,
                             n_params=count_parameters(s1), val_MAE=val_mae_patient(preds["val"], ds, target),
                             **{f"test_{k}": m[k] for k in ("MAE", "RMSE", "STD", "ME", "R2", "R")}))

            # (b) IBI_ANN and (c) cascade — alpha chosen on validation
            for variant in ("IBI_ANN", "cascade"):
                def design(split):
                    i = splits[split]
                    if variant == "IBI_ANN":
                        return Xi[i]
                    est = oof[:, c] if split == "train" else s1_pred[split][:, c]
                    return np.column_stack([Xi[i], est])

                best = None
                for alpha in ALPHAS:
                    net = small_net(seed, alpha).fit(design("train"), Y[tr, c])
                    vm = val_mae_patient(net.predict(design("val")), ds, target)
                    if best is None or vm < best[0]:
                        best = (vm, alpha, net)
                vm, alpha, net = best
                preds = {s: net.predict(design(s)) for s in splits}
                d = OUT / target / variant / f"seed{seed}"
                m = evaluate_and_save(preds, ds, target, d, title=f"Samimi {variant} ({target.upper()})",
                                      verbose=False)
                bundle = {"stage2": net, "ibi_columns": icols, "alpha": alpha}
                n_par = count_parameters(net)
                if variant == "cascade":
                    bundle["stage1_morph"] = s1
                    n_par += count_parameters(s1)
                joblib.dump(bundle, d / "model.joblib", compress=3)
                rows.append(dict(config=variant, target=target.upper(), seed=seed, n_params=n_par,
                                 alpha=alpha, val_MAE=vm,
                                 **{f"test_{k}": m[k] for k in ("MAE", "RMSE", "STD", "ME", "R2", "R")}))
                print(f"  {target.upper()} {variant:9s} α={alpha:<7g} val MAE={vm:6.2f}  test MAE={m['MAE']:6.2f}")
            print(f"  {target.upper()} morph_MLP           val MAE={rows[-3]['val_MAE']:6.2f}  "
                  f"test MAE={rows[-3]['test_MAE']:6.2f}")

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(OUT / "summary_per_seed.csv", index=False)
    agg = per_seed.groupby(["config", "target"]).agg(
        n_params=("n_params", "first"),
        **{f"{c}_mean": (c, "mean") for c in ["val_MAE", "test_MAE", "test_RMSE", "test_STD", "test_ME", "test_R2"]},
        **{f"{c}_sd": (c, "std") for c in ["val_MAE", "test_MAE", "test_STD", "test_ME", "test_R2"]},
    ).reset_index()
    agg.to_csv(OUT / "summary.csv", index=False)

    # representative seed (for paired statistical tests): median validation MAE — chosen on val, never on test
    rep = {}
    for target in ("SBP", "DBP"):
        s = per_seed[(per_seed.config == "cascade") & (per_seed.target == target)].sort_values("val_MAE")
        rep[target] = int(s.iloc[len(s) // 2]["seed"])
    save_json({"headline": "cascade", "seeds": SEEDS, "representative_seed": rep,
               "paper": "Samimi & Dajani 2023 (ref 24)"}, OUT / "headline.json")
    print("\n", agg.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
