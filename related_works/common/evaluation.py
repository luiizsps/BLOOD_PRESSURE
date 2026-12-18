"""
Evaluation identical to the proposed CNN-COIN model
(SQI/train_ppg_cnn_coin_v5.compute_metrics / evaluate_all_splits):

  error = predicted − true
  MAE, RMSE, R² (sklearn), STD = np.std(error) (ddof = 0), ME = mean(error)

computed at two levels:
  segment level — one prediction per 10-s segment
  patient level — mean prediction per patient vs mean reference per patient
                  (the headline level reported in the paper, N = 375 test patients)

Output files use the same names and columns as SQI/results_final/<target>_*/ so
the two can be read with the same code:
  metrics_{split}.csv, metrics_summary.csv,
  patient_metrics_{split}.csv, patient_metrics_summary.csv,
  predictions_test.csv, patient_predictions_test.csv
plus (new) standards.csv with AAMI / BHS grading of the test patients.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SPLITS = ("train", "val", "test")


def _pearson(a, b) -> float:
    """Pearson R; defined as 0 for a constant prediction (e.g. the dummy model)."""
    if np.std(b) < 1e-9 * max(1.0, np.abs(b).max()):
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(pearsonr(a, b)[0])


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    errors = y_pred - y_true
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "STD": float(np.std(errors)),
        "ME": float(np.mean(errors)),
        "n": int(len(y_true)),
        # extra (not in the CNN-COIN CSVs, appended at the end so columns still line up)
        "R": _pearson(y_true, y_pred),
    }


def aggregate_by_patient(y_true, y_pred, patient_ids):
    """Same as SQI/train_ppg_cnn_coin_v5.aggregate_by_patient."""
    df = pd.DataFrame({"pid": patient_ids, "t": y_true, "p": y_pred})
    g = df.groupby("pid", sort=True)
    out = g.agg(mean_true=("t", "mean"), mean_predicted=("p", "mean"), n_segments=("t", "size"))
    return out.index.to_numpy(), out["mean_true"].to_numpy(), out["mean_predicted"].to_numpy(), \
        out["n_segments"].to_numpy()


def bp_standards(y_true, y_pred) -> dict:
    """AAMI/ANSI SP10 (|ME| ≤ 5 mmHg and STD ≤ 8 mmHg, n ≥ 85) and BHS grading
    (cumulative % of |error| ≤ 5/10/15 mmHg; A: 60/85/95, B: 50/75/90, C: 40/65/85).
    STD here uses ddof=1 (the AAMI definition); it differs from the ddof=0 STD in
    the metric files by < 0.2 % for N = 375."""
    e = np.asarray(y_pred, float) - np.asarray(y_true, float)
    ae = np.abs(e)
    p5, p10, p15 = (100 * np.mean(ae <= t) for t in (5, 10, 15))
    grade = "D"
    for g, (a, b, c) in (("A", (60, 85, 95)), ("B", (50, 75, 90)), ("C", (40, 65, 85))):
        if p5 >= a and p10 >= b and p15 >= c:
            grade = g
            break
    me, sd = float(e.mean()), float(e.std(ddof=1))
    return {"AAMI_ME": me, "AAMI_SD": sd, "AAMI_pass": bool(abs(me) <= 5 and sd <= 8 and len(e) >= 85),
            "BHS_le5": p5, "BHS_le10": p10, "BHS_le15": p15, "BHS_grade": grade, "n": int(len(e))}


def _save(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def evaluate_and_save(preds: dict[str, np.ndarray], ds, target: str, out_dir: Path,
                      title: str = "", verbose: bool = True) -> dict:
    """preds: {'train': y_hat_train, 'val': ..., 'test': ...} in Dataset order
    (ds.idx(split)).  Writes all CSVs + a patient-level scatter plot and returns
    the test patient-level metrics."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y = ds.y(target)
    seg_rows, pat_rows = [], []
    test_pat = None
    for split in SPLITS:
        if split not in preds:
            continue
        idx = ds.idx(split)
        yt, yp, pid = y[idx], np.asarray(preds[split], float), ds.subject_id[idx]
        assert len(yp) == len(idx) and np.isfinite(yp).all(), f"bad predictions for {split}"

        seg = compute_metrics(yt, yp) | {"split": split, "target": target.upper(), "level": "segment"}
        _save([seg], out_dir / f"metrics_{split}.csv")
        seg_rows.append(seg)

        uid, mt, mp, nseg = aggregate_by_patient(yt, yp, pid)
        pat = compute_metrics(mt, mp) | {"split": split, "target": target.upper(), "level": "patient"}
        _save([pat], out_dir / f"patient_metrics_{split}.csv")
        pat_rows.append(pat)
        if verbose:
            print(f"    [{split:5s}] segment MAE={seg['MAE']:6.2f}  |  patient MAE={pat['MAE']:6.2f} "
                  f"RMSE={pat['RMSE']:6.2f} STD={pat['STD']:6.2f} ME={pat['ME']:+6.2f} R2={pat['R2']:+.3f}")

        if split == "test":
            pd.DataFrame({"patient_id": pid, "true": yt, "predicted": yp, "error": yp - yt}) \
                .to_csv(out_dir / "predictions_test.csv", index=False)
            pd.DataFrame({"patient_id": uid, "mean_true": mt, "mean_predicted": mp,
                          "error": mp - mt, "n_segments": nseg}) \
                .to_csv(out_dir / "patient_predictions_test.csv", index=False)
            std_rows = [bp_standards(mt, mp) | {"level": "patient"},
                        bp_standards(yt, yp) | {"level": "segment"}]
            _save(std_rows, out_dir / "standards.csv")
            test_pat = pat
            _scatter(mt, mp, target, out_dir / "plots" / "patient_scatter_test.png", title, pat)

    _save(seg_rows, out_dir / "metrics_summary.csv")
    _save(pat_rows, out_dir / "patient_metrics_summary.csv")
    return test_pat


def _scatter(y_true, y_pred, target, path: Path, title: str, m: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, s=12, alpha=0.6, color="#2a6fdb", edgecolors="none")
    lo, hi = min(y_true.min(), y_pred.min()) - 5, max(y_true.max(), y_pred.max()) + 5
    ax.plot([lo, hi], [lo, hi], color="#555", lw=1, ls="--")
    ax.set_xlim(lo, hi), ax.set_ylim(lo, hi)
    ax.set_xlabel(f"Reference mean {target.upper()} (mmHg)")
    ax.set_ylabel(f"Predicted mean {target.upper()} (mmHg)")
    ax.set_title(f"{title}\nMAE={m['MAE']:.2f}  STD={m['STD']:.2f}  R²={m['R2']:.3f}", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
