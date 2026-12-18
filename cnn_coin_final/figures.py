"""
Figures of the final CNN-COIN (seed 42) for the article.

  figures/scatter_sbp.jpeg, scatter_dbp.jpeg   per-patient scatter (SQI/plot_patient_predictions.py style)
  figures/learning_curves.jpeg                 Huber loss and MAE, train vs validation, SBP and DBP
  figures/plots_{sbp,dbp}/                     the full plot set of SQI/plot_patient_predictions.py

Run:  env/bin/python -m cnn_coin_final.figures
"""
from __future__ import annotations

import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from cnn_coin_final.pipeline import FIGURES, MODELS, ROOT, SEED  # noqa: E402


def _to_jpeg(png, jpeg):
    Image.open(png).convert("RGB").save(jpeg, quality=95)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    run = lambda t: MODELS / t / f"seed{SEED}"  # noqa: E731
    subprocess.run([sys.executable, str(ROOT / "SQI" / "plot_patient_predictions.py"),
                    "--csv_sbp", str(run("sbp") / "patient_predictions_test.csv"),
                    "--csv_dbp", str(run("dbp") / "patient_predictions_test.csv"),
                    "--output_dir", str(FIGURES)], check=True)
    for t in ("sbp", "dbp"):
        _to_jpeg(FIGURES / f"plots_{t}" / "scatter_patient.png", FIGURES / f"scatter_{t}.jpeg")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for i, t in enumerate(("sbp", "dbp")):
        h = pd.read_csv(run(t) / "history.csv")
        ep = h.index + 1
        best = int(h.val_loss.idxmin()) + 1
        for j, (k, lab) in enumerate((("loss", "Huber loss"), ("mae", "MAE (mmHg)"))):
            ax = axes[i, j]
            ax.plot(ep, h[k], lw=1.5, label="Train")
            ax.plot(ep, h[f"val_{k}"], lw=1.5, label="Validation")
            ax.axvline(best, color="grey", ls="--", lw=1, label=f"Best epoch ({best})")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(lab)
            ax.set_title(f"{t.upper()} - {lab.split(' (')[0]}")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "learning_curves.png", dpi=200)
    plt.close(fig)
    _to_jpeg(FIGURES / "learning_curves.png", FIGURES / "learning_curves.jpeg")
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
