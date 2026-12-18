| Target | Experiment | Params | Val MAE | Test MAE ± STD | Seeds: MAE mean ± SD | ME | R² | ΔMAE vs article [95 % CI] | Wilcoxon p | AAMI | BHS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SBP | CNN-COIN as published (seed 42) | 40,000 | 10.37 | 9.52 ± 12.21 | — | +0.52 | 0.138 | — | — | ✗ | D |
| SBP | CNN-COIN, PPG + morph + demo (article inputs, re-trained) — 3-seed ensemble | 147,090 | 10.41 | 9.60 ± 12.19 | 9.64 ± 0.13 | +0.62 | 0.140 | +0.08 [-0.16, +0.31] | 0.413 | ✗ | D |
| SBP | CNN-COIN, PPG + morph (no demographics) — 3-seed ensemble | 131,730 | 10.43 | 9.67 ± 12.45 | 9.70 ± 0.11 | -0.29 | 0.105 | +0.15 [-0.13, +0.44] | 0.424 | ✗ | D |
| SBP | CNN-COIN, PPG only — 3-seed ensemble | 110,226 | 10.48 | 9.65 ± 12.38 | 9.69 ± 0.01 | -0.26 | 0.115 | +0.12 [-0.12, +0.38] | 0.379 | ✗ | D |
| SBP | CNN-COIN, PPG/PPG'/PPG'' + morph + demo — 3-seed ensemble | 152,874 | 10.49 | 9.58 ± 12.29 | 9.68 ± 0.10 | +0.27 | 0.129 | +0.06 [-0.16, +0.29] | 0.427 | ✗ | D |
| SBP | CNN-COIN, PPG/PPG'/PPG'' + morph — 3-seed ensemble | 137,514 | 10.59 | 9.59 ± 12.30 | 9.63 ± 0.13 | -0.16 | 0.127 | +0.07 [-0.19, +0.32] | 0.598 | ✗ | D |
| SBP | CNN-COIN, PPG + morph + demo + 10 related-work features — 3-seed ensemble | 177,810 | 10.39 | 9.44 ± 12.09 | 9.49 ± 0.12 | +0.07 | 0.157 | -0.08 [-0.31, +0.15] | 0.637 | ✗ | D |
| SBP | CNN-COIN, PPG + morph + 10 related-work features — 3-seed ensemble | 162,450 | 10.44 | 9.56 ± 12.31 | 9.63 ± 0.13 | -0.09 | 0.126 | +0.03 [-0.23, +0.31] | 0.879 | ✗ | D |
| SBP | XGBoost, all (173 features) | 83,203 | 10.49 | 9.63 ± 12.37 | — | +0.12 | 0.117 | +0.11 [-0.26, +0.48] | 0.663 | ✗ | D |
| SBP | XGBoost, all_no_demo (150 features) | 36,465 | 10.60 | 9.70 ± 12.58 | — | +0.25 | 0.087 | +0.17 [-0.20, +0.57] | 0.392 | ✗ | D |
| SBP | XGBoost, morph (7 features) | 45,151 | 11.52 | 10.04 ± 12.54 | — | +0.58 | 0.091 | +0.51 [+0.00, +1.04] | 0.058 | ✗ | D |
| SBP | XGBoost, morph_demo (12 features) | 8,741 | 11.52 | 9.87 ± 12.33 | — | -0.10 | 0.123 | +0.35 [-0.19, +0.88] | 0.214 | ✗ | D |
| SBP | Blend: CNN-COIN baseline ensemble × 0.6 + XGBoost all × 0.4 | — | 10.31 | 9.48 ± 12.13 | — | +0.42 | 0.151 | -0.04 [-0.28, +0.21] | 0.769 | ✗ | D |
| SBP | Blend: CNN-COIN baseline ensemble × 0.9 + XGBoost morph_demo × 0.1 | — | 10.40 | 9.49 ± 12.07 | — | +0.55 | 0.158 | -0.03 [-0.26, +0.20] | 0.873 | ✗ | D |
| SBP | Blend: CNN-COIN no_demo ensemble × 0.6 + XGBoost all_no_demo × 0.4 | — | 10.34 | 9.60 ± 12.37 | — | -0.08 | 0.117 | +0.08 [-0.20, +0.36] | 0.563 | ✗ | D |
| SBP | Blend: CNN-COIN no_demo ensemble × 0.9 + XGBoost morph × 0.1 | — | 10.43 | 9.60 ± 12.34 | — | -0.21 | 0.122 | +0.08 [-0.18, +0.35] | 0.749 | ✗ | D |
| DBP | CNN-COIN as published (seed 42) | 40,000 | 6.40 | 6.49 ± 7.94 | — | -1.78 | 0.134 | — | — | ✓ | C |
| DBP | CNN-COIN, PPG + morph + demo (article inputs, re-trained) — 3-seed ensemble | 147,090 | 6.37 | 6.37 ± 7.87 | 6.42 ± 0.03 | -1.35 | 0.164 | -0.12 [-0.28, +0.04] | 0.346 | ✓ | C |
| DBP | CNN-COIN, PPG + morph (no demographics) — 3-seed ensemble | 131,730 | 6.76 | 6.54 ± 8.10 | 6.57 ± 0.12 | -1.37 | 0.117 | +0.05 [-0.23, +0.33] | 0.354 | ✗ | C |
| DBP | CNN-COIN, PPG only — 3-seed ensemble | 110,226 | 6.71 | 6.55 ± 8.09 | 6.58 ± 0.07 | -1.31 | 0.121 | +0.05 [-0.23, +0.33] | 0.416 | ✗ | C |
| DBP | CNN-COIN, PPG/PPG'/PPG'' + morph + demo — 3-seed ensemble | 152,874 | 6.29 | 6.37 ± 7.86 | 6.40 ± 0.13 | -1.40 | 0.165 | -0.12 [-0.30, +0.05] | 0.515 | ✓ | C |
| DBP | CNN-COIN, PPG/PPG'/PPG'' + morph — 3-seed ensemble | 137,514 | 6.66 | 6.57 ± 8.06 | 6.60 ± 0.03 | -1.32 | 0.127 | +0.07 [-0.20, +0.35] | 0.387 | ✗ | C |
| DBP | CNN-COIN, PPG + morph + demo + 10 related-work features — 3-seed ensemble | 177,810 | 6.33 | 6.36 ± 7.88 | 6.42 ± 0.06 | -1.15 | 0.169 | -0.13 [-0.30, +0.03] | 0.220 | ✓ | C |
| DBP | CNN-COIN, PPG + morph + 10 related-work features — 3-seed ensemble | 162,450 | 6.72 | 6.61 ± 8.13 | 6.63 ± 0.01 | -1.27 | 0.113 | +0.11 [-0.16, +0.39] | 0.201 | ✗ | C |
| DBP | XGBoost, all (173 features) | 56,948 | 6.59 | 6.28 ± 7.88 | — | -0.30 | 0.185 | -0.21 [-0.50, +0.09] | 0.099 | ✓ | C |
| DBP | XGBoost, all_no_demo (150 features) | 292,980 | 6.93 | 6.53 ± 8.18 | — | -0.90 | 0.112 | +0.03 [-0.29, +0.35] | 0.356 | ✗ | C |
| DBP | XGBoost, morph (7 features) | 21,819 | 7.31 | 6.59 ± 8.27 | — | -1.27 | 0.083 | +0.10 [-0.31, +0.49] | 0.666 | ✗ | C |
| DBP | XGBoost, morph_demo (12 features) | 26,750 | 7.13 | 6.37 ± 8.00 | — | -0.22 | 0.161 | -0.12 [-0.50, +0.25] | 0.220 | ✗ | C |
| DBP | Blend: CNN-COIN baseline ensemble × 0.7 + XGBoost all × 0.3 | — | 6.34 | 6.25 ± 7.76 | — | -1.04 | 0.197 | -0.24 [-0.42, -0.08] | 0.023 | ✓ | C |
| DBP | Blend: CNN-COIN baseline ensemble × 1.0 + XGBoost morph_demo × 0.0 | — | 6.37 | 6.37 ± 7.87 | — | -1.35 | 0.164 | -0.12 [-0.28, +0.04] | 0.346 | ✓ | C |
| DBP | Blend: CNN-COIN no_demo ensemble × 1.0 + XGBoost all_no_demo × 0.0 | — | 6.76 | 6.54 ± 8.10 | — | -1.37 | 0.117 | +0.05 [-0.23, +0.33] | 0.354 | ✗ | C |
| DBP | Blend: CNN-COIN no_demo ensemble × 1.0 + XGBoost morph × 0.0 | — | 6.76 | 6.54 ± 8.10 | — | -1.37 | 0.117 | +0.05 [-0.23, +0.33] | 0.354 | ✗ | C |

Patient-level test metrics (N = 375 patients), mmHg. ΔMAE < 0 = better than the published CNN-COIN. Ensembles average the seeds' segment predictions; params are summed over members.
