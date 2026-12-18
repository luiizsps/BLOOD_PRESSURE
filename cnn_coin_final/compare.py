"""
Final comparison: the final CNN-COIN against
  * every replicated related work (headline configs, related_works/),
  * the previous CNN-COIN of the article (PPG + morph + demographics, SQI/results_final),
  * the input ablation (experiments/, same seed 42).

Paired statistics on per-patient absolute errors (N = 375 test patients):
  ΔMAE = MAE_other − MAE_final  (> 0 ⇒ final CNN-COIN better),
  95 % patient-bootstrap CI (5,000 resamples, same resamples for every method) and
  Wilcoxon signed-rank p-value.

Outputs (cnn_coin_final/results/):
  final_metrics.csv          patient- and segment-level metrics of the final model
  comparison.csv / .md       every row above with ΔMAE CI and p
  table_results.tex          Table "results" for the article
  table_replication.tex      Table "comparison" for the article
  table_ablation.tex         Table "ablation" for the article

Run:  env/bin/python -m cnn_coin_final.compare
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from cnn_coin_final.pipeline import MODELS, RESULTS, SEED
from experiments.common import ROOT
from related_works.common.evaluation import bp_standards, compute_metrics
from related_works.compare_all import METHODS, _headline_dir, _n_params

N_BOOT = 5000
EXP = ROOT / "experiments" / "results" / "cnn_coin"
OLD = ROOT / "SQI" / "results_final"

ABLATION = [  # (experiments config, label)
    ("ppg_only", "PPG"),
    ("no_demo", "PPG + morph"),
    ("baseline", "PPG + morph + demo"),
    ("rich", "PPG + morph + demo + RW-10"),
    ("rich_no_demo", "PPG + morph + RW-10 (final)"),
]
TEX_NAME = {  # related-work label -> (cite key, model, input)
    "Mahardika 2023": ("mahardika2023", "CNN-LSTM", "PPG (2 cycles)"),
    "Slapničar 2019 (ResNet)": ("slapnicar2019", "ResNet+GRU", "PPG, PPG$'$, PPG$''$"),
    "Slapničar 2019 (classical)": ("slapnicar2019", "Random Forest", "28 cycle features"),
    "Nishan 2024": ("nishan2024", "SVR", "Feat. + age/sex"),
    "Chowdhury 2020": ("chowdhury2020", "GPR", "Feat. + demo."),
    "Chowdhury 2024": ("chowdhury2024", "Linear Regression", "4 PPG statistics"),
    "Samimi 2023": ("samimi2023", "ANN", "Morph. + IBI"),
    "Slapničar 2019 (dummy)": (None, "Training mean", "--"),
}


def _rf_nodes(run_dir) -> int:
    """Random forest size reported as its total number of tree nodes (split nodes + leaves)."""
    import joblib
    rf = joblib.load(run_dir / "model.joblib")["rf"]
    return int(sum(e.tree_.node_count for e in rf.estimators_))


def _patient(path) -> pd.DataFrame:
    return pd.read_csv(path).set_index("patient_id").sort_index()


def _row(name, group, p, ref, boot_idx, **extra):
    assert (p.index == ref.index).all() and np.allclose(p.mean_true, ref.mean_true, atol=1e-3)
    m = compute_metrics(p.mean_true, p.mean_predicted)
    s = bp_standards(p.mean_true, p.mean_predicted)
    r = dict(method=name, group=group, **{k: m[k] for k in ("MAE", "RMSE", "STD", "ME", "R2", "R", "n")},
             AAMI_pass=s["AAMI_pass"], BHS_grade=s["BHS_grade"], BHS_le5=s["BHS_le5"],
             BHS_le10=s["BHS_le10"], BHS_le15=s["BHS_le15"], **extra)
    err = np.abs(p.mean_predicted - p.mean_true).to_numpy()
    ref_err = np.abs(ref.mean_predicted - ref.mean_true).to_numpy()
    if group != "final":
        d = err - ref_err
        b = d[boot_idx].mean(1)
        r.update(dMAE=d.mean(), dMAE_lo=np.percentile(b, 2.5), dMAE_hi=np.percentile(b, 97.5),
                 wilcoxon_p=wilcoxon(err, ref_err).pvalue)
    return r


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows, final_rows = [], []
    for target in ("sbp", "dbp"):
        T = target.upper()
        fd = MODELS / target / f"seed{SEED}"
        ref = _patient(fd / "patient_predictions_test.csv")
        rng = np.random.default_rng(0)
        boot_idx = rng.integers(0, len(ref), size=(N_BOOT, len(ref)))
        n_final = int(pd.read_json(fd / "train_info.json", typ="series")["n_params"])
        # deployed size: the soft input-to-tuple mapping W_map (264 x 128) collapses to 128 wire indices
        # and the constant minterm table (16 x 4) is logic, so neither is stored at inference
        n_deployed = n_final - 264 * 128 - 16 * 4
        rows.append(_row("CNN-COIN final", "final", ref, ref, boot_idx, target=T, n_params=n_final,
                         n_params_deployed=n_deployed))
        # segment-level metrics too
        seg = pd.read_csv(fd / "metrics_test.csv").iloc[0]
        st = pd.read_csv(fd / "standards.csv")
        final_rows.append({"target": T, **{f"patient_{k}": rows[-1][k] for k in ("MAE", "RMSE", "STD", "ME", "R2", "R")},
                           **{f"segment_{k}": seg[k] for k in ("MAE", "RMSE", "STD", "ME", "R2")},
                           "AAMI_pass": rows[-1]["AAMI_pass"], "BHS": rows[-1]["BHS_grade"],
                           "BHS_le5/10/15": f"{st.BHS_le5[0]:.1f}/{st.BHS_le10[0]:.1f}/{st.BHS_le15[0]:.1f}",
                           "n_params": n_final, "n_params_deployed": n_deployed})
        # previous article model
        rows.append(_row("CNN-COIN (article, PPG + morph + demo)", "previous",
                         _patient(OLD / f"{target}_morph_demo" / "patient_predictions_test.csv"), ref, boot_idx,
                         target=T, n_params=49030))
        # related works
        for refno, folder, label, model, feats, *rest in METHODS:
            sub = rest[0] if rest else "results"
            d, meta = _headline_dir(folder, label, target, sub)
            cfg = d.parent.name if d.name.startswith("seed") else d.name
            rows.append(_row(label, "related", _patient(d / "patient_predictions_test.csv"), ref, boot_idx,
                             target=T, refno=refno, model=model, features=feats, config=cfg,
                             n_params=_rf_nodes(d) if "classical" in label else
                             (_n_params(folder, cfg, target, sub) or (1 if "dummy" in label else None))))
        # ablation
        for cfg, lab in ABLATION:
            f = lambda s, c=cfg: EXP / target / c / f"seed{s}"  # noqa: E731
            rows.append(_row(f"Ablation: {lab}", "ablation", _patient(f(SEED) / "patient_predictions_test.csv"),
                             ref, boot_idx, target=T, config=cfg,
                             n_params=int(pd.read_json(f(SEED) / "train_info.json", typ="series")["n_params"])))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "comparison.csv", index=False)
    pd.DataFrame(final_rows).to_csv(RESULTS / "final_metrics.csv", index=False)
    _markdown(df)
    _tex_results(pd.DataFrame(final_rows))
    _tex_replication(df)
    _tex_ablation(df)
    cols = ["target", "method", "MAE", "STD", "ME", "R2", "AAMI_pass", "BHS_grade", "dMAE", "dMAE_lo",
            "dMAE_hi", "wilcoxon_p", "n_params"]
    print(df[cols].round(3).to_string(index=False))


def _k(n):
    if n is None or pd.isna(n):
        return "ND"
    n = int(n)
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}k" if n >= 1e3 else str(n)


def _ci(r, tex=False):
    if pd.isna(r.get("dMAE")):
        return "--" if tex else "—"
    sig = r.dMAE_lo > 0 or r.dMAE_hi < 0
    s = f"{r.dMAE:+.2f} [{r.dMAE_lo:+.2f}, {r.dMAE_hi:+.2f}]"
    if tex:
        s = s.replace("-", "$-$").replace("+", "$+$")
        return s + "$^{*}$" if sig and r.wilcoxon_p < 0.05 else s
    return s + (" *" if sig and r.wilcoxon_p < 0.05 else "")


def _markdown(df):
    out = []
    for T in ("SBP", "DBP"):
        out += [f"### {T}", "", "| Method | Params | MAE ± STD | ME | R² | AAMI | BHS | ΔMAE vs final [95 % CI] | p |",
                "|---|---|---|---|---|---|---|---|---|"]
        for _, r in df[df.target == T].iterrows():
            p = "—" if pd.isna(r.get("wilcoxon_p")) else f"{r.wilcoxon_p:.3f}"
            out.append(f"| {r.method} | {_k(r.n_params)} | {r.MAE:.2f} ± {r.STD:.2f} | {r.ME:+.2f} | {r.R2:.3f} | "
                       f"{'✓' if r.AAMI_pass else '✗'} | {r.BHS_grade} | {_ci(r)} | {p} |")
        out.append("")
    out.append("Patient-level test metrics (N = 375), mmHg. ΔMAE = MAE(method) − MAE(final CNN-COIN); "
               "> 0 means the final model is better. * = bootstrap CI excludes 0 and Wilcoxon p < 0.05.")
    (RESULTS / "comparison.md").write_text("\n".join(out) + "\n")


def _tex_results(f):
    s, d = f[f.target == "SBP"].iloc[0], f[f.target == "DBP"].iloc[0]
    L = [r"\begin{tabular}{|l|c|c|}", r"\hline", r"\textbf{Metric} & \textbf{SBP} & \textbf{DBP} \\", r"\hline"]
    for lab, k, fmt in [("MAE (mmHg)", "patient_MAE", "{:.2f}"), ("RMSE (mmHg)", "patient_RMSE", "{:.2f}"),
                        ("STD (mmHg)", "patient_STD", "{:.2f}"), ("ME (mmHg)", "patient_ME", "${:+.2f}$"),
                        ("$R^2$", "patient_R2", "{:.3f}")]:
        L += [f"{lab} & {fmt.format(s[k])} & {fmt.format(d[k])} \\\\", r"\hline"]
    L.append(r"\end{tabular}")
    (RESULTS / "table_results.tex").write_text("\n".join(L) + "\n")


def _tex_replication(df):
    L = [r"\begin{tabular}{|l|l|l|c|c|c|c|c|}", r"\hline",
         r"\textbf{Ref.} & \textbf{Model} & \textbf{Input} & \textbf{Params} & \textbf{SBP MAE$\pm$STD} & "
         r"\textbf{SBP $\Delta$MAE [95\% CI]} & \textbf{DBP MAE$\pm$STD} & \textbf{DBP $\Delta$MAE [95\% CI]} \\",
         r"\hline"]
    rel = df[df.group == "related"]
    order = rel[rel.target == "SBP"].sort_values("MAE").method.tolist()
    for m in order:
        s, d = (rel[(rel.method == m) & (rel.target == T)].iloc[0] for T in ("SBP", "DBP"))
        key, model, inp = TEX_NAME[m]
        cite = rf"\cite{{{key}}}" if key else "--"
        L += [f"{cite} & {model} & {inp} & {_k(s.n_params)} & {s.MAE:.2f}$\\pm${s.STD:.2f} & {_ci(s, True)} & "
              f"{d.MAE:.2f}$\\pm${d.STD:.2f} & {_ci(d, True)} \\\\", r"\hline"]
    s, d = (df[(df.group == "final") & (df.target == T)].iloc[0] for T in ("SBP", "DBP"))
    L += [rf"\textbf{{This work}} & \textbf{{CNN-COIN}} & \textbf{{PPG + 17 features}} & \textbf{{{_k(s.n_params_deployed)}}} & "
          rf"\textbf{{{s.MAE:.2f}$\pm${s.STD:.2f}}} & -- & \textbf{{{d.MAE:.2f}$\pm${d.STD:.2f}}} & -- \\", r"\hline",
          r"\end{tabular}"]
    (RESULTS / "table_replication.tex").write_text("\n".join(L) + "\n")


def _tex_ablation(df):
    L = [r"\begin{tabular}{|l|c|c|}", r"\hline",
         r"\textbf{CNN-COIN input} & \textbf{SBP MAE} & \textbf{DBP MAE} \\", r"\hline"]
    ab = df[df.group == "ablation"]
    for cfg, lab in ABLATION:
        s, d = (ab[(ab.config == cfg) & (ab.target == T)].iloc[0] for T in ("SBP", "DBP"))
        tl = lab.replace("RW-10", "10 RW").replace(" (final)", "")
        cell = lambda r: "{:.2f}".format(r.MAE)  # noqa: E731
        row = f"{tl} & {cell(s)} & {cell(d)} \\\\"
        L += [(r"\textbf{" + tl + "} & \\textbf{" + cell(s) + "} & \\textbf{" + cell(d) + "} \\\\")
              if "final" in lab else row, r"\hline"]
    L.append(r"\end{tabular}")
    (RESULTS / "table_ablation.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
