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
