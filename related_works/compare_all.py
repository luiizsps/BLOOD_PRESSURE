"""
Cross-paper comparison on the CNN-COIN test set (375 patients, patient-level).

For every replicated paper the *headline* configuration (the paper's own best
pipeline, fixed in advance in results/headline.json — never chosen on test) is
compared with the proposed CNN-COIN model (SQI/results_final):

  * the paper's metrics (MAE, RMSE, STD, ME, R², Pearson R) — same definitions
  * AAMI (|ME| ≤ 5, SD ≤ 8 mmHg) and BHS grade
  * paired tests on per-patient absolute errors vs CNN-COIN:
      Wilcoxon signed-rank p-value and a 95 % patient-bootstrap CI of ΔMAE
      (ΔMAE = MAE_baseline − MAE_CNN-COIN; > 0 ⇒ CNN-COIN better)

Outputs (related_works/results/):
  comparison_headline.csv      one row per method × target (headline configs)
  comparison_all_configs.csv   every configuration of every replication
  comparison_table.tex         LaTeX table, same layout as Table "comparison"
  comparison_table.md          Markdown version

Run from the repo root (after the ref*/run.py scripts):
    env/bin/python -m related_works.compare_all
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from related_works.common.data import REFERENCE_DIR, RELATED_DIR
from related_works.common.evaluation import bp_standards, compute_metrics

OUT = RELATED_DIR / "results"
N_BOOT = 5000

METHODS = [
    # (ref, folder, label, model description, features[, results sub-folder])
    ("[17]", "ref17_mahardika2023_cnn_lstm", "Mahardika 2023", "CNN-LSTM", "2-cycle PPG windows (200 samples)"),
    ("[20]", "ref20_slapnicar2019_resnet_gru", "Slapničar 2019 (ResNet)", "Spectro-temporal ResNet + GRU",
     "5-s PPG, PPG', PPG''", "results_resnet"),
    ("[20]", "ref20_slapnicar2019_resnet_gru", "Slapničar 2019 (dummy)", "Mean of training", "—"),
    ("[20]", "ref20_slapnicar2019_resnet_gru", "Slapničar 2019 (classical)", "Random Forest",
     "28 per-cycle PPG features"),
    ("[21]", "ref21_nishan2024_svr", "Nishan 2024", "SVR (RBF)", "PPG + age/sex, ReliefF-15"),
    ("[22]", "ref22_chowdhury2020_gpr", "Chowdhury 2020", "GPR (optimised)", "PPG + demographics, ReliefF"),
    ("[23]", "ref23_chowdhury2024_linreg", "Chowdhury 2024", "Linear regression", "4 PPG statistics"),
    ("[24]", "ref24_samimi2023_ann", "Samimi 2023", "ANN cascade", "7 morphology + 6 IBI dynamics"),
]


def _cfg(meta: dict, label: str, target: str) -> str:
    if "dummy" in label:
        return "Dummy"
    h = meta["headline"]
    return h[target.upper()] if isinstance(h, dict) else h


def _headline_dir(folder: str, label: str, target: str, sub: str = "results") -> tuple[Path, dict]:
    res = RELATED_DIR / folder / sub
    meta = json.loads((res / "headline.json").read_text())
    d = res / target / _cfg(meta, label, target)
    if "representative_seed" in meta:                       # multi-seed methods (ANN / DL)
        d = d / f"seed{meta['representative_seed'][target.upper()]}"
    return d, meta


def _seed_stats(folder: str, cfg: str, target: str, sub: str = "results") -> dict | None:
    f = RELATED_DIR / folder / sub / "summary_per_seed.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    df = df[(df.config == cfg) & (df.target == target.upper())]
    return {k: (df[f"test_{k}"].mean(), df[f"test_{k}"].std()) for k in ("MAE", "STD", "ME", "R2")} | \
        {"n_seeds": (len(df), 0)}


def _n_params(folder: str, cfg: str, target: str, sub: str = "results") -> int | None:
    f = RELATED_DIR / folder / sub / "summary.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    r = df[(df.config == cfg) & (df.target == target.upper())]
    return int(r["n_params"].iloc[0]) if len(r) else None


# Numbers reported in the original papers (MAE ± SD, mmHg) and their own dataset / validation
REPORTED = {
    "Mahardika 2023": ("3.64 ± 7.04", "2.39 ± 3.79", "MIMIC-III (55), random segment split"),
    "Slapničar 2019 (ResNet)": ("15.41", "12.38", "MIMIC-III (510), LOSO, no personalisation"),
    "Slapničar 2019 (dummy)": ("19.17", "10.22", "MIMIC-III (510), LOSO"),
    "Slapničar 2019 (classical)": ("18.34", "13.86", "MIMIC-III (510), LOSO"),
    "Nishan 2024": ("2.49 ± 7.82", "1.43 ± 4.02", "PPG-BP (125), 10-fold CV"),
    "Chowdhury 2020": ("3.02 (RMSE 6.74)", "1.74 (RMSE 3.59)", "PPG-BP (126), 10-fold CV"),
    "Chowdhury 2024": ("4.75 ± 2.78", "3.34 ± 2.60", "PPG-BP (153), random 80/20 segments"),
    "Samimi 2023": ("7.41 ± 10.40", "3.32 ± 4.89", "MIMIC-II/UCI (200 + 25 new)"),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    for target in ("sbp", "dbp"):
        ref = pd.read_csv(REFERENCE_DIR / f"{target}_morph_demo" / "patient_predictions_test.csv")
        ref = ref.set_index("patient_id").sort_index()
        ref_err = np.abs(ref["mean_predicted"] - ref["mean_true"]).to_numpy()
        m = compute_metrics(ref["mean_true"], ref["mean_predicted"])
        s = bp_standards(ref["mean_true"], ref["mean_predicted"])
        rows.append(dict(ref="This work", method="CNN-COIN (proposed)", model="CNN-COIN",
                         features="PPG + 7 morphology + 5 demographics", target=target.upper(),
                         n_params=40_000, **{k: m[k] for k in ("MAE", "RMSE", "STD", "ME", "R2", "R", "n")},
                         AAMI_pass=s["AAMI_pass"], BHS_grade=s["BHS_grade"],
                         BHS_le5=s["BHS_le5"], BHS_le10=s["BHS_le10"], BHS_le15=s["BHS_le15"]))
        n = len(ref_err)
        boot_idx = rng.integers(0, n, size=(N_BOOT, n))

        for refno, folder, label, model, feats, *rest in METHODS:
            sub = rest[0] if rest else "results"
            try:
                d, meta = _headline_dir(folder, label, target, sub)
                p = pd.read_csv(d / "patient_predictions_test.csv").set_index("patient_id").sort_index()
            except FileNotFoundError:
                print(f"  (skipping {label} {target.upper()}: results not found)")
                continue
            assert (p.index == ref.index).all(), "test patients differ from the CNN-COIN reference"
            assert np.allclose(p["mean_true"], ref["mean_true"], atol=1e-3), "reference BP differs"
            err = np.abs(p["mean_predicted"] - p["mean_true"]).to_numpy()
            m = compute_metrics(p["mean_true"], p["mean_predicted"])
            s = bp_standards(p["mean_true"], p["mean_predicted"])
            diff = err - ref_err
            boot = diff[boot_idx].mean(axis=1)
            cfg = _cfg(meta, label, target)
            row = dict(ref=refno, method=label, model=model, features=feats, target=target.upper(),
                       n_params=_n_params(folder, cfg, target, sub) or (1 if "dummy" in label else None),
                       **{k: m[k] for k in ("MAE", "RMSE", "STD", "ME", "R2", "R", "n")},
                       AAMI_pass=s["AAMI_pass"], BHS_grade=s["BHS_grade"],
                       BHS_le5=s["BHS_le5"], BHS_le10=s["BHS_le10"], BHS_le15=s["BHS_le15"],
                       dMAE_vs_CNNCOIN=float(diff.mean()),
                       dMAE_CI95_lo=float(np.percentile(boot, 2.5)),
                       dMAE_CI95_hi=float(np.percentile(boot, 97.5)),
                       wilcoxon_p=float(wilcoxon(err, ref_err).pvalue), config=cfg, source=str(d))
            ss = _seed_stats(folder, cfg, target, sub) if d.name.startswith("seed") else None
            if ss:
                for k, (mu, sd) in ss.items():
                    row[f"seeds_{k}_mean"], row[f"seeds_{k}_sd"] = mu, sd
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "comparison_headline.csv", index=False)

    # every configuration of every replication
    allc = []
    for _, folder, _, _, _, *rest in METHODS:
        sub = rest[0] if rest else "results"
        f = RELATED_DIR / folder / sub / "summary.csv"
        if f.exists():
            t = pd.read_csv(f)
            t.insert(0, "replication", f"{folder}/{sub}")
            allc.append(t)
    if allc:
        pd.concat(allc, ignore_index=True).drop_duplicates().to_csv(OUT / "comparison_all_configs.csv",
                                                                     index=False)
    _tables(df)
    show = df[["ref", "method", "target", "MAE", "STD", "ME", "RMSE", "R2", "AAMI_pass", "BHS_grade",
               "dMAE_vs_CNNCOIN", "dMAE_CI95_lo", "dMAE_CI95_hi", "wilcoxon_p"]]
    print(show.round(3).to_string(index=False))


def _fmt_params(n):
    if n is None or (isinstance(n, float) and np.isnan(n)):
        return "ND"
    n = int(n)
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 1_000:
        return f"{n / 1e3:.0f}k"
    return str(n)


def _tables(df: pd.DataFrame) -> None:
    order = df[df.target == "SBP"][["ref", "method", "model", "features"]].drop_duplicates()
    lines_md = ["| Ref. | Method | Model | Params (SBP / DBP) | SBP MAE ± STD | SBP ME | SBP R² | "
                "DBP MAE ± STD | DBP ME | DBP R² | AAMI (SBP/DBP) | BHS (SBP/DBP) | "
                "Originally reported SBP / DBP (dataset, validation) |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    lines_tex = [r"\begin{tabular}{|l|l|l|c|c|c|}", r"\hline",
                 r"\textbf{Ref.} & \textbf{Model} & \textbf{Parameters} & \textbf{SBP MAE $\pm$ STD} & "
                 r"\textbf{DBP MAE $\pm$ STD} & \textbf{BHS (SBP/DBP)} \\", r"\hline"]
    for _, o in order.iterrows():
        s = df[(df.method == o.method) & (df.target == "SBP")].iloc[0]
        d = df[(df.method == o.method) & (df.target == "DBP")]
        if not len(d):
            continue
        d = d.iloc[0]
        star = lambda r: "" if r.get("wilcoxon_p") is None or pd.isna(r.get("wilcoxon_p")) else (  # noqa
            "*" if r["wilcoxon_p"] < 0.05 else "")
        aami = lambda r: "✓" if r["AAMI_pass"] else "✗"  # noqa
        lines_md.append(
            f"| {o.ref} | {o.method} | {o.model} | {_fmt_params(s.n_params)} / {_fmt_params(d.n_params)} | "
            f"{s.MAE:.2f} ± {s.STD:.2f}{star(s)} | {s.ME:+.2f} | {s.R2:.3f} | "
            f"{d.MAE:.2f} ± {d.STD:.2f}{star(d)} | {d.ME:+.2f} | {d.R2:.3f} | {aami(s)} / {aami(d)} | "
            f"{s.BHS_grade} / {d.BHS_grade} | "
            + (f"{REPORTED[o.method][0]} / {REPORTED[o.method][1]} ({REPORTED[o.method][2]})"
               if o.method in REPORTED else "—") + " |")
        bold = o.ref == "This work"
        b = (lambda t: r"\textbf{" + t + "}") if bold else (lambda t: t)
        lines_tex.append(" & ".join([
            b(o.ref.replace("[", r"\cite{ref").replace("]", "}") if not bold else o.ref),
            b(o.model), b(_fmt_params(s.n_params)),
            b(f"{s.MAE:.2f}$\\pm${s.STD:.2f}"), b(f"{d.MAE:.2f}$\\pm${d.STD:.2f}"),
            b(f"{s.BHS_grade}/{d.BHS_grade}")]) + r" \\ \hline")
    lines_md.append("")
    if "seeds_MAE_mean" in df:
        for _, r in df[df.seeds_MAE_mean.notna()].iterrows():
            lines_md.append(f"* {r.method} {r.target}: representative seed shown (median validation MAE); "
                            f"over {int(r.seeds_n_seeds_mean)} seeds test MAE = {r.seeds_MAE_mean:.2f} ± "
                            f"{r.seeds_MAE_sd:.2f}, STD = {r.seeds_STD_mean:.2f}.")
        lines_md.append("")
    lines_md.append("All methods trained on the same 1,753 training patients and evaluated on the same 375 "
                    "test patients (patient-level means, N = 375). * paired Wilcoxon p < 0.05 vs CNN-COIN.")
    lines_tex.append(r"\end{tabular}")
    (OUT / "comparison_table.md").write_text("\n".join(lines_md) + "\n")
    (OUT / "comparison_table.tex").write_text(
        "% Replicated related work on the CNN-COIN data (PulseDB/VitalDB, patient-level test, N=375).\n"
        "% Replace \\cite{refNN} with the bib keys used in the paper (e.g. ref21 -> nishan2024).\n"
        + "\n".join(lines_tex) + "\n")


if __name__ == "__main__":
    main()
