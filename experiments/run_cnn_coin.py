"""
CNN-COIN experiments (GPU), 3 seeds each, SBP and DBP.

  baseline          PPG + 7 morph + 5 demo — the article's model, re-trained
  no_demo           PPG + 7 morph            (user request: no demographic data)
  ppg_only          PPG only                 (reference; the article's Table II setting)
  deriv             PPG, PPG', PPG'' + morph + demo   (idea from Slapničar [20]: derivatives
                                                       lowered the ResNet SBP MAE 10.24 → 9.67)
  deriv_no_demo     PPG, PPG', PPG'' + morph
  rich              PPG + morph + demo + the 10 best related-work features
                    (RReliefF on training patients, from the pool of Chowdhury [22],
                    Nishan [21] and Samimi [24] features; demographic-derived ones excluded)
  rich_no_demo      the same without the 5 demographics

Run:  env/bin/python -m experiments.run_cnn_coin [config ...]
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from experiments.common import RESULTS, columns, feature_table, get_dataset, row_from_dir
from experiments.cnn_coin import ppg_input, scale_features, train_eval
from related_works.common.dl import setup_tf
from related_works.common.evaluation import save_json
from related_works.common.feature_selection import rrelieff

OUT = RESULTS / "cnn_coin"
SEEDS = [42, 1, 2]
K_RICH = 10
CONFIGS = {  # name: (channels, feature recipe)
    "baseline": (1, "morph+demo"),
    "no_demo": (1, "morph"),
    "ppg_only": (1, "none"),
    "deriv": (3, "morph+demo"),
    "deriv_no_demo": (3, "morph"),
    "rich": (1, "morph+demo+rich"),
    "rich_no_demo": (1, "morph+rich"),
}


def rich_columns(df, ds, target):
    f = OUT / "rich_selected_features.json"
    sel = json.loads(f.read_text()) if f.exists() else {}
    if target not in sel:
        pool = columns(df, ["chowdhury", "nishan", "ibi"], demographics=False)
        X = df[pool].to_numpy(float)
        tr = ds.idx("train")
        w = rrelieff(X[tr], ds.y(target)[tr], k=10, max_instances=3000, seed=0)
        order = np.argsort(w)[::-1][:K_RICH]
        sel[target] = [pool[i] for i in order]
        OUT.mkdir(parents=True, exist_ok=True)
        save_json(sel, f)
    return sel[target]


def features(df, ds, target, recipe):
    cols = []
    if "morph" in recipe:
        cols += columns(df, ["morph"], demographics=False)
    if "demo" in recipe:
        cols += columns(df, ["demo"], demographics=True)
    if "rich" in recipe:
        cols += rich_columns(df, ds, target)
    if not cols:
        return np.empty((len(ds), 0), np.float32), cols
    F = df[cols].to_numpy(float)
    med = np.nanmedian(F[ds.idx("train")], axis=0)          # NaN → training median before scaling
    F = np.where(np.isnan(F), med, F)
    return scale_features(F, ds), cols


def main(names):
    setup_tf(4)
    ds = get_dataset()
    df = feature_table(ds)
    ppg = {c: ppg_input(ds, c) for c in {1, 3}}
    rows = []
    for name in names:
        ch, recipe = CONFIGS[name]
        for target in ("sbp", "dbp"):
            F, cols = features(df, ds, target, recipe)
            for seed in SEEDS:
                d = OUT / target / name / f"seed{seed}"
                info = train_eval(ds, target, ppg[ch], F, seed, d, title=f"CNN-COIN {name} seed{seed}")
                r = row_from_dir(d, {"config": name, "target": target.upper(), "seed": seed,
                                     "n_params": info["n_params"], "epochs": info["epochs"],
                                     "features": len(cols)})
                rows.append(r)
                print(f"  {target.upper()} {name:14s} seed{seed:<3d} val MAE {r['val_MAE']:6.2f}  "
                      f"test MAE {r['test_MAE']:6.2f}  STD {r['test_STD']:6.2f}  R2 {r['test_R2']:+.3f}  "
                      f"({info['epochs']} ep, {info['seconds'] / 60:.1f} min)", flush=True)
            save_json({"columns": cols}, OUT / target / name / "features.json")
    new = pd.DataFrame(rows)
    f = OUT / "summary_per_seed.csv"
    if f.exists():
        old = pd.read_csv(f)
        new = pd.concat([old[~old.set_index(["config", "target", "seed"]).index.isin(
            new.set_index(["config", "target", "seed"]).index)], new])
    new.to_csv(f, index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or list(CONFIGS))
