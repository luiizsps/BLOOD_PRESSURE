"""
Compare every experiment with the article's CNN-COIN (SQI/results_final).

Rows
  * Article CNN-COIN: the published predictions (single run, seed 42).
  * CNN-COIN configs: mean ± SD of the test metrics over 3 seeds, and the
    3-seed ensemble (mean of the seeds' segment predictions).
  * XGBoost feature sets.
  * Blends: CNN-COIN 3-seed ensemble + XGBoost, weight w ∈ {0, 0.1, …, 1} chosen
    on validation patient MAE (never on test).
Paired statistics against the article's CNN-COIN on the 375 test patients:
ΔMAE (positive = worse than the article), 95 % patient-bootstrap CI, Wilcoxon p.

Writes results/comparison.csv and results/comparison.md.
Run:  env/bin/python -m experiments.compare
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments.common import RESULTS, ROOT, get_dataset
from related_works.common.evaluation import aggregate_by_patient, bp_standards, compute_metrics

N_BOOT = 5000
REF = ROOT / "SQI/results_final"
LABELS = {
    "baseline": "CNN-COIN, PPG + morph + demo (article inputs, re-trained)",
    "no_demo": "CNN-COIN, PPG + morph (no demographics)",
    "ppg_only": "CNN-COIN, PPG only",
    "deriv": "CNN-COIN, PPG/PPG'/PPG'' + morph + demo",
    "deriv_no_demo": "CNN-COIN, PPG/PPG'/PPG'' + morph",
    "rich": "CNN-COIN, PPG + morph + demo + 10 related-work features",
    "rich_no_demo": "CNN-COIN, PPG + morph + 10 related-work features",
}


def patient_level(ds, target, pred, split="test"):
    idx = ds.idx(split)
    uid, mt, mp, _ = aggregate_by_patient(ds.y(target)[idx], pred[idx], ds.subject_id[idx])
    return uid, mt, mp


def main():
    ds = get_dataset()
    rng = np.random.default_rng(0)
    rows = []
    for target in ("sbp", "dbp"):
        ref = pd.read_csv(REF / f"{target}_morph_demo/patient_predictions_test.csv").sort_values("patient_id")
        ref_err = np.abs(ref.mean_predicted - ref.mean_true).to_numpy()
        boot = rng.integers(0, len(ref), size=(N_BOOT, len(ref)))

        def add(group, name, label, pred, seeds_stats=None, n_params=None, note=""):
            uid, mt, mp = patient_level(ds, target, pred)
            assert (uid.astype(str) == ref.patient_id.astype(str).to_numpy()).all()
            assert np.allclose(mt, ref.mean_true, atol=1e-3)
            m = compute_metrics(mt, mp)
            _, vt, vp = patient_level(ds, target, pred, "val")
            err = np.abs(mp - mt)
            diff = err - ref_err
            b = diff[boot].mean(1)
            s = bp_standards(mt, mp)
            row = {"target": target.upper(), "group": group, "config": name, "method": label,
                   "n_params": n_params, "val_MAE": compute_metrics(vt, vp)["MAE"],
                   **{k: m[k] for k in ("MAE", "STD", "ME", "RMSE", "R2")},
                   "dMAE_vs_article": diff.mean(), "dMAE_CI_lo": np.percentile(b, 2.5),
                   "dMAE_CI_hi": np.percentile(b, 97.5),
                   "wilcoxon_p": wilcoxon(err, ref_err).pvalue if np.any(diff) else 1.0,
                   "AAMI_pass": s["AAMI_pass"], "BHS_grade": s["BHS_grade"], "note": note}
            if seeds_stats is not None:
                row.update(seeds_stats)
            rows.append(row)

        # article reference
        rows.append({"target": target.upper(), "group": "reference", "config": "article",
                     "method": "CNN-COIN as published (seed 42)", "n_params": 40000,
                     "val_MAE": pd.read_csv(REF / f"{target}_morph_demo/patient_metrics_val.csv").MAE.iloc[0],
                     **compute_metrics(ref.mean_true.to_numpy(), ref.mean_predicted.to_numpy()),
                     "dMAE_vs_article": 0.0, **{k: bp_standards(ref.mean_true, ref.mean_predicted)[k]
                                                 for k in ("AAMI_pass", "BHS_grade")}})

        # CNN-COIN experiments
        ens = {}
        cc = RESULTS / "cnn_coin" / target
        for name in LABELS:
            seed_dirs = sorted((cc / name).glob("seed*/pred_all.npy")) if (cc / name).exists() else []
            if not seed_dirs:
                continue
            preds = [np.load(p) for p in seed_dirs]
            per = [compute_metrics(*patient_level(ds, target, p)[1:]) for p in preds]
            st = {f"seeds_{k}_mean": np.mean([q[k] for q in per]) for k in ("MAE", "STD", "R2")} | \
                 {f"seeds_{k}_sd": np.std([q[k] for q in per], ddof=1) for k in ("MAE", "STD", "R2")} | \
                 {"n_seeds": len(preds)}
            npar = json.loads((seed_dirs[0].parent / "train_info.json").read_text())["n_params"]
            ens[name] = np.mean(preds, 0)
            add("cnn_coin", name, LABELS[name] + f" — {len(preds)}-seed ensemble", ens[name], st, npar * len(preds))

        # XGBoost
        xg = {}
        for d in sorted((RESULTS / "xgboost" / target).glob("*/pred_all.npy")):
            info = json.loads((d.parent / "train_info.json").read_text())
            xg[d.parent.name] = np.load(d)
            add("xgboost", d.parent.name, f"XGBoost, {d.parent.name} ({info['n_features']} features)",
                xg[d.parent.name], n_params=info["n_params"])

        # blends (weight on validation only)
        for a, b in (("baseline", "all"), ("baseline", "morph_demo"), ("no_demo", "all_no_demo"),
                     ("no_demo", "morph")):
            if a in ens and b in xg:
                best = min(np.round(np.arange(0, 1.01, 0.1), 1), key=lambda w: compute_metrics(
                    *patient_level(ds, target, w * ens[a] + (1 - w) * xg[b], "val")[1:])["MAE"])
                add("blend", f"{a}+xgb_{b}", f"Blend: CNN-COIN {a} ensemble × {best} + XGBoost {b} × {1 - best:.1f}",
                    best * ens[a] + (1 - best) * xg[b], note=f"w_cnn={best} (chosen on validation)")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "comparison.csv", index=False)
    _markdown(df)
    print(df[["target", "config", "val_MAE", "MAE", "STD", "R2", "dMAE_vs_article", "dMAE_CI_lo",
              "dMAE_CI_hi", "wilcoxon_p"]].round(3).to_string(index=False))


def _markdown(df):
    lines = ["| Target | Experiment | Params | Val MAE | Test MAE ± STD | Seeds: MAE mean ± SD | ME | R² | "
             "ΔMAE vs article [95 % CI] | Wilcoxon p | AAMI | BHS |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        seeds = f"{r.seeds_MAE_mean:.2f} ± {r.seeds_MAE_sd:.2f}" if pd.notna(r.get("seeds_MAE_mean")) else "—"
        dm = "—" if r.group == "reference" else f"{r.dMAE_vs_article:+.2f} [{r.dMAE_CI_lo:+.2f}, {r.dMAE_CI_hi:+.2f}]"
        p = "—" if r.group == "reference" else f"{r.wilcoxon_p:.3f}"
        npar = "—" if pd.isna(r.n_params) else f"{int(r.n_params):,}"
        lines.append(f"| {r.target} | {r.method} | {npar} | {r.val_MAE:.2f} | {r.MAE:.2f} ± {r.STD:.2f} | {seeds} | "
                     f"{r.ME:+.2f} | {r.R2:.3f} | {dm} | {p} | {'✓' if r.AAMI_pass else '✗'} | {r.BHS_grade} |")
    lines += ["", "Patient-level test metrics (N = 375 patients), mmHg. ΔMAE < 0 = better than the published "
              "CNN-COIN. Ensembles average the seeds' segment predictions; params are summed over members."]
    (RESULTS / "comparison.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
