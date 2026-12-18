# Related work replicated on the CNN-COIN data

This folder re-runs the methods of the related works cited in the CNN-COIN paper
(`papers/our_work/paper.tex`, Tables I and IV) on **our data and our protocol**, so that the comparison in
the paper no longer mixes datasets, cohort sizes and validation schemes.

Deep-learning models are re-trained where the local hardware (GeForce MX350, 2 GB; 8-thread CPU) and
data allow it: [17] and [20]. [18] and [19] were dropped because they are supervised with **ABP
waveforms**, which our data does not contain ([19] also needs a subject-calibrated protocol).

## Fairness protocol (applies to every replication)

| Element | How it is guaranteed |
|---|---|
| Same segments | `common/data.py` loads `SQI/subsets/*_labelled.npz` through the loader functions of `SQI/load_data.py` (manual_label = 1, finite features): 13,795 segments, 2,503 patients |
| Same split | port of `SQI/train_ppg_cnn_coin_v5.split_by_patient_segment_count`, the version that produced `SQI/results_final`: test = 375 patients with the most segments, train 1,753, val 375. `verify_against_reference()` asserts that the test patients, the segment order and the labels match `SQI/results_final/*/predictions_test.csv` exactly; every run script calls it |
| Same training data | every model is fitted on the 8,391 training segments only |
| No test-set tuning | every choice a paper made by CV or optimisation (hyper-parameters, number of selected features, ANN regularisation) is made on the **validation patients**; feature selection is fitted on **training patients only** |
| Every test segment predicted | failed fiducial points become NaN and are median-imputed (training medians); no segment is dropped, so N = 3,657 segments / 375 patients for every method |
| Same metrics | `common/evaluation.py` copies `compute_metrics` of the CNN-COIN script (error = pred − true; MAE, RMSE, R², STD with ddof = 0, ME) at segment and **patient** level (mean of predictions per patient vs mean reference). Re-scoring the CNN-COIN predictions with it reproduces the paper's numbers exactly |
| Same output format | each configuration writes `metrics_*.csv`, `patient_metrics_*.csv`, `*_summary.csv`, `predictions_test.csv` and `patient_predictions_test.csv` with the same columns as `SQI/results_final`, plus `standards.csv` (AAMI / BHS), `model.joblib` and `plots/patient_scatter_test.png` |
| Headline chosen a priori | for each paper the headline configuration is that paper's own best pipeline (`results/headline.json`), never the variant that happens to do best on test |

## What is replicated

| Ref. | Paper | Original model | Status | Folder |
|---|---|---|---|---|
| [17] | Mahardika 2023 | CNN-LSTM | ✓ (Keras/GPU, paper's grid-search winners, 3 seeds) | `ref17_mahardika2023_cnn_lstm/` |
| [18] | Ibtehaz 2022 | PPG2ABP (U-Net + MultiResUNet) | ✗ needs ABP waveforms (not stored); ~22 M params on a 2-GB GPU | `ref18_ibtehaz2022_ppg2abp/` (README only) |
| [19] | Tang 2022 | W-Net | ✗ needs ABP waveforms, and trains on every test subject | `ref19_tang2022_wnet/` (README only) |
| [20] | Slapničar 2019 | ResNet + GRU | ✓ spectro-temporal ResNet (no personalisation, Keras/GPU, 3 seeds), plus the paper's classical RF and dummy baselines | `ref20_slapnicar2019_resnet_gru/` |
| [21] | Nishan 2024 | SVR / RFR / DTR / KNR + CFS / ReliefF | ✓ | `ref21_nishan2024_svr/` |
| [22] | Chowdhury 2020 | GPR / ensemble trees + ReliefF / mRMR / CFS | ✓ | `ref22_chowdhury2020_gpr/` |
| [23] | Chowdhury 2024 | linear regression on 4 statistics | ✓ | `ref23_chowdhury2024_linreg/` |
| [24] | Samimi 2023 | ANN cascade (morphology + IBI dynamics) | ✓ (small tabular MLPs, ~23 k params, CPU/scikit-learn) | `ref24_samimi2023_ann/` |

Each folder's README lists the paper's method step by step, what was reproduced, and every deviation
with its reason.

## How to run (from the repository root)

```bash
env/bin/python -m related_works.common.data                       # check that the split is identical (seconds)
env/bin/python -m related_works.ref23_chowdhury2024_linreg.run    # ~30 s
env/bin/python -m related_works.ref20_slapnicar2019_resnet_gru.run  # ~3 min
env/bin/python -m related_works.ref24_samimi2023_ann.run          # ~10–40 min
env/bin/python -m related_works.ref21_nishan2024_svr.run          # ~1 h
env/bin/python -m related_works.ref22_chowdhury2020_gpr.run       # 1–3 h
env/bin/python -m related_works.ref17_mahardika2023_cnn_lstm.run  # GPU, ~1–3 h
env/bin/python -m related_works.ref20_slapnicar2019_resnet_gru.run_resnet  # GPU, ~2–5 h
env/bin/python -m related_works.compare_all                       # comparison tables + paired tests
```

Feature extraction is cached in each `ref*/cache/` folder; delete it to recompute.

## Results

Test set: 375 patients (patient-level means), as in the CNN-COIN paper. Headline configuration of each
paper (fixed in advance or chosen on validation). * = paired Wilcoxon p < 0.05 vs CNN-COIN.
`results/comparison_headline.csv` also holds the ΔMAE vs CNN-COIN with 95 % patient-bootstrap CIs.
`results/comparison_all_configs.csv` holds every configuration that was trained, and
`results/comparison_table.tex` is a LaTeX version.

| Ref. | Method | Model | Params (SBP / DBP) | SBP MAE ± STD | SBP ME | SBP R² | DBP MAE ± STD | DBP ME | DBP R² | AAMI (SBP/DBP) | BHS (SBP/DBP) | Originally reported SBP / DBP (dataset, validation) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| This work | CNN-COIN (proposed) | CNN-COIN | 40k / 40k | 9.52 ± 12.21 | +0.52 | 0.138 | 6.49 ± 7.94 | -1.78 | 0.134 | ✗ / ✓ | D / C | — |
| [17] | Mahardika 2023 | CNN-LSTM | 46k / 46k | 9.60 ± 12.36 | -1.54 | 0.105 | 6.72 ± 8.35 | -1.92 | 0.038 | ✗ / ✗ | D / C | 3.64 ± 7.04 / 2.39 ± 3.79 (MIMIC-III (55), random segment split) |
| [20] | Slapničar 2019 (ResNet) | Spectro-temporal ResNet + GRU | 1.0M / 1.0M | 9.56 ± 12.22 | -1.09 | 0.132 | 6.49 ± 8.18 | -1.15 | 0.107 | ✗ / ✗ | D / C | 15.41 / 12.38 (MIMIC-III (510), LOSO, no personalisation) |
| [20] | Slapničar 2019 (dummy) | Mean of training | 1 / 1 | 10.62 ± 13.17* | +1.19 | -0.008 | 7.07 ± 8.74* | -0.21 | -0.001 | ✗ / ✗ | D / C | 19.17 / 10.22 (MIMIC-III (510), LOSO) |
| [20] | Slapničar 2019 (classical) | Random Forest | 14.4M / 14.4M | 9.65 ± 12.21 | +0.91 | 0.136 | 6.52 ± 8.09 | -0.38 | 0.141 | ✗ / ✗ | D / C | 18.34 / 13.86 (MIMIC-III (510), LOSO) |
| [21] | Nishan 2024 | SVR (RBF) | 134k / 113k | 10.01 ± 12.70 | -0.42 | 0.069 | 6.49 ± 8.01 | -1.04 | 0.146 | ✗ / ✗ | D / C | 2.49 ± 7.82 / 1.43 ± 4.02 (PPG-BP (125), 10-fold CV) |
| [22] | Chowdhury 2020 | GPR (optimised) | 260k / 260k | 10.00 ± 12.66 | +0.57 | 0.074 | 6.45 ± 8.15 | -0.16 | 0.129 | ✗ / ✗ | D / C | 3.02 (RMSE 6.74) / 1.74 (RMSE 3.59) (PPG-BP (126), 10-fold CV) |
| [23] | Chowdhury 2024 | Linear regression | 5 / 5 | 10.56 ± 13.13* | +1.03 | -0.000 | 6.87 ± 8.56 | -0.54 | 0.037 | ✗ / ✗ | D / C | 4.75 ± 2.78 / 3.34 ± 2.60 (PPG-BP (153), random 80/20 segments) |
| [24] | Samimi 2023 | ANN cascade | 23k / 23k | 10.50 ± 13.10* | -0.03 | 0.010 | 6.96 ± 8.69 | -1.04 | -0.004 | ✗ / ✗ | D / C | 7.41 ± 10.40 / 3.32 ± 4.89 (MIMIC-II/UCI (200 + 25 new)) |

* Mahardika 2023 SBP: representative seed shown (median validation MAE); over 3 seeds test MAE = 9.66 ± 0.13, STD = 12.37.
* Slapničar 2019 (ResNet) SBP: representative seed shown (median validation MAE); over 3 seeds test MAE = 9.67 ± 0.12, STD = 12.25.
* Samimi 2023 SBP: representative seed shown (median validation MAE); over 5 seeds test MAE = 10.55 ± 0.05, STD = 13.09.
* Mahardika 2023 DBP: representative seed shown (median validation MAE); over 3 seeds test MAE = 6.70 ± 0.10, STD = 8.36.
* Slapničar 2019 (ResNet) DBP: representative seed shown (median validation MAE); over 3 seeds test MAE = 6.56 ± 0.07, STD = 8.24.
* Samimi 2023 DBP: representative seed shown (median validation MAE); over 5 seeds test MAE = 6.94 ± 0.02, STD = 8.67.

All methods trained on the same 1,753 training patients and evaluated on the same 375 test patients (patient-level means, N = 375). * paired Wilcoxon p < 0.05 vs CNN-COIN.

### Main findings

* **No replicated method is significantly better than CNN-COIN** on any target. CNN-COIN has the lowest SBP MAE
  (9.52). For DBP, Chowdhury 2020 (6.45), Slapničar ResNet (6.49) and Nishan (6.49) are tied with it
  (|ΔMAE| < 0.05 mmHg, CIs straddle 0).
* The methods **closest to CNN-COIN** are the two models with ≥ 25 × more parameters (Slapničar ResNet ≈ 1.0 M,
  Slapničar RF ≈ 14 M stored values), plus Mahardika's CNN-LSTM (46 k, similar size). The methods with fewer
  inputs (Chowdhury 2024 LR, Samimi ANN) and the dummy are significantly worse on SBP.
* All original papers report 2–8 mmHg SBP MAE. On a patient-disjoint split of 2,503 patients, every method,
  CNN-COIN included, ends up at 9.5–10.6 mmHg SBP / 6.4–7.1 DBP. Most of the gap to the published numbers is
  explained by the evaluation protocol (segment-level/random splits, tiny cohorts, subject calibration), not
  by the models.
* No method meets AAMI for SBP; on this test set only CNN-COIN meets it for DBP (|ME| ≤ 5 and SD ≤ 8). Its
  DBP SD of 7.94 is just below the 8 mmHg limit, so this is marginal. All methods are BHS grade D (SBP) / C (DBP).

