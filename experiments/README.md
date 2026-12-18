# CNN-COIN improvement experiments

> The configuration `rich_no_demo` (PPG + 7 morph + 10 related-work features, no demographics, seed 42) was adopted
> as the article's final model. It is packaged with its own code, models and comparison in `cnn_coin_final/`.

Every experiment here uses the same data protocol as the article and as `related_works/`:
PulseDB VitalDB with 10-s segments at 125 Hz, and the identical patient split, checked segment by segment against
`SQI/results_final`. Results are given per patient over the 375 test patients.
Whatever is fitted (scalers, feature selection, early stopping, blend weights, XGBoost hyper-parameters) is fitted on
train or validation only.
Each experiment is compared with the published CNN-COIN predictions
(`SQI/results_final/{SBP,DBP}_morph_demo/patient_predictions_test.csv`) using a paired patient-bootstrap 95 % CI of
ΔMAE (5,000 resamples) and a Wilcoxon test on the per-patient absolute errors.

## Files

| File | What it does |
|---|---|
| `common.py` | Loads and verifies the dataset, builds the feature table (our morph/demo features plus related-work features from the `related_works` caches) and the demographic filter. |
| `cnn_coin.py` | Port of `SQI/train_ppg_cnn_coin_v5.py` (CNN, then COIN through `mlcoin_lib`, Huber δ=10, Adam 1e-3, 100 epochs, ReduceLROnPlateau, EarlyStopping 20). |
| `run_cnn_coin.py` | 7 input configurations × 2 targets × 3 seeds (42, 1, 2). |
| `run_xgboost.py` | XGBoost on 4 feature sets: a 40-config random search with early stopping, selected by validation patient MAE. |
| `compare.py` | Builds the comparison table: 3-seed ensembles, XGBoost, and CNN-COIN×XGBoost blends (weight chosen on validation). |
| `results/` | The models (`model.weights.h5`, `model.json`), predictions, metric CSVs, `comparison.csv`, `comparison.md`. |

Re-run: `env/bin/python -m experiments.run_cnn_coin`, `env/bin/python -m experiments.run_xgboost`, then
`env/bin/python -m experiments.compare`. Finished runs are cached and skipped.

## What was tried and why

| Config | Idea | Source |
|---|---|---|
| `baseline` | The article's inputs (PPG + 7 mPTP morph + 5 demographics), re-trained with 3 seeds | the article |
| `no_demo` | PPG + morph, no Age/BMI/Gender/Height/Weight | user request |
| `ppg_only` | PPG waveform only | ablation |
| `deriv`, `deriv_no_demo` | PPG, PPG′ and PPG″ as 3 input channels | Slapničar 2019 (ResNet on PPG + derivatives); VPG/APG features in Chowdhury 2020 and Nishan |
| `rich`, `rich_no_demo` | Adds the top 10 related-work features (RReliefF on train, no demographics in the pool) to the feature branch | Chowdhury 2020 and Nishan feature sets |
| XGBoost `morph_demo`, `morph`, `all`, `all_no_demo` | Gradient boosting on hand-crafted features only (`all` = about 170 features: ours plus Chowdhury, Nishan and IBI) | user request |
| Blends | Weighted mean of the CNN-COIN ensemble and XGBoost, weight ∈ {0, 0.1, …, 1} picked on validation | standard ensembling |

The 10 selected related-work features are listed in `results/cnn_coin/rich_selected_features.json`: mostly
Nishan's APG/VPG amplitudes and Chowdhury's width and time ratios.

## Results (test, patient-level, mmHg)

Ensemble = mean of the 3 seeds' predictions. "Seeds" = mean ± SD of the single-seed MAEs. Δ = MAE − article MAE.
Bold Δ = significant (the CI excludes 0 and p < 0.05).

### SBP (article: 9.52 ± 12.21)

| Experiment | Test MAE ± STD | Seeds | Δ [95 % CI] | p |
|---|---|---|---|---|
| Re-trained baseline (article inputs) | 9.60 ± 12.19 | 9.64 ± 0.13 | +0.08 [−0.16, +0.31] | 0.41 |
| No demographics | 9.67 ± 12.45 | 9.70 ± 0.11 | +0.15 [−0.13, +0.44] | 0.42 |
| PPG only | 9.65 ± 12.38 | 9.69 ± 0.01 | +0.12 [−0.12, +0.38] | 0.38 |
| + derivatives | 9.58 ± 12.29 | 9.68 ± 0.10 | +0.06 [−0.16, +0.29] | 0.43 |
| + derivatives, no demographics | 9.59 ± 12.30 | 9.63 ± 0.13 | +0.07 [−0.19, +0.32] | 0.60 |
| + related-work features | **9.44 ± 12.09** | 9.49 ± 0.12 | −0.08 [−0.31, +0.15] | 0.64 |
| + related-work features, no demographics | 9.56 ± 12.31 | 9.63 ± 0.13 | +0.03 [−0.23, +0.31] | 0.88 |
| XGBoost, all features | 9.63 ± 12.37 | — | +0.11 [−0.26, +0.48] | 0.66 |
| XGBoost, all features, no demographics | 9.70 ± 12.58 | — | +0.17 [−0.20, +0.57] | 0.39 |
| XGBoost, morph + demo | 9.87 ± 12.33 | — | +0.35 [−0.19, +0.88] | 0.21 |
| XGBoost, morph | 10.04 ± 12.54 | — | +0.51 [+0.00, +1.04] | 0.06 |
| Blend baseline 0.6 + XGB all 0.4 | 9.48 ± 12.13 | — | −0.04 [−0.28, +0.21] | 0.77 |
| Blend no_demo 0.6 + XGB all_no_demo 0.4 | 9.60 ± 12.37 | — | +0.08 [−0.20, +0.36] | 0.56 |

### DBP (article: 6.49 ± 7.94)

| Experiment | Test MAE ± STD | Seeds | Δ [95 % CI] | p |
|---|---|---|---|---|
| Re-trained baseline (article inputs) | 6.37 ± 7.87 | 6.42 ± 0.03 | −0.12 [−0.28, +0.04] | 0.35 |
| No demographics | 6.54 ± 8.10 | 6.57 ± 0.12 | +0.05 [−0.23, +0.33] | 0.35 |
| PPG only | 6.55 ± 8.09 | 6.58 ± 0.07 | +0.05 [−0.23, +0.33] | 0.42 |
| + derivatives | 6.37 ± 7.86 | 6.40 ± 0.13 | −0.12 [−0.30, +0.05] | 0.52 |
| + derivatives, no demographics | 6.57 ± 8.06 | 6.60 ± 0.03 | +0.07 [−0.20, +0.35] | 0.39 |
| + related-work features | 6.36 ± 7.88 | 6.42 ± 0.06 | −0.13 [−0.30, +0.03] | 0.22 |
| + related-work features, no demographics | 6.61 ± 8.13 | 6.63 ± 0.01 | +0.11 [−0.16, +0.39] | 0.20 |
| XGBoost, all features | 6.28 ± 7.88 | — | −0.21 [−0.50, +0.09] | 0.10 |
| XGBoost, all features, no demographics | 6.53 ± 8.18 | — | +0.03 [−0.29, +0.35] | 0.36 |
| XGBoost, morph + demo | 6.37 ± 8.00 | — | −0.12 [−0.50, +0.25] | 0.22 |
| XGBoost, morph | 6.59 ± 8.27 | — | +0.10 [−0.31, +0.49] | 0.67 |
| **Blend baseline 0.7 + XGB all 0.3** | **6.25 ± 7.76** | — | **−0.24 [−0.42, −0.08]** | **0.023** |

In three DBP blends (baseline + XGB morph_demo; no_demo + XGB all_no_demo; no_demo + XGB morph), validation chose an
XGBoost weight of 0, so they are the CNN-COIN ensemble alone. The full table, with R², ME, AAMI, BHS and parameter
counts, is in `results/comparison.md`.

## Findings

1. **The published result reproduces.** Re-training with the article's inputs gives single-seed MAEs of 9.64 ± 0.13
   (SBP) and 6.42 ± 0.03 (DBP), against 9.52 and 6.49 in the article. The published SBP seed is about 1 SD better than
   the average seed, so differences of ~0.1 mmHg between models are within seed noise.
2. **Demographics matter little.** Dropping them costs about +0.1 mmHg SBP and +0.15 mmHg DBP. Neither difference is
   significant, and PPG-only performs about the same as PPG + morph. Without demographics, mean errors stay
   biased (DBP ME ≈ −1.3) and R² drops (DBP 0.16 → 0.12).
3. **Derivative channels (Slapničar) change nothing**: SBP 9.58, DBP 6.37.
4. **Related-work features (`rich`)** give the best single-architecture SBP (9.44 ensemble, 9.49 seed mean). The gain
   is not significant.
5. **XGBoost alone matches CNN-COIN only when given the large related-work feature pool.** On the article's 12
   features it is worse for SBP (9.87). On all features it gives the best single-model DBP (6.28, not significant).
6. **CNN-COIN + XGBoost is the only significant improvement**: DBP 6.25 (Δ −0.24, CI −0.42 to −0.08, p = 0.023).
   About 8 comparisons per target were made, so after a multiple-comparison correction this would no longer be
   significant. Treat it as a promising lead, not a confirmed gain. The blend also needs about 3× CNN-COIN's
   parameters, plus the XGBoost model.
7. No experiment changes the AAMI/BHS verdicts: SBP fails AAMI with grade D, DBP passes AAMI with grade C
   (no-demographic variants narrowly fail AAMI's SD ≤ 8 criterion).

## Caveats

- The port counts 49,030 parameters per CNN-COIN, against "~40k" in the article. The architecture follows v5
  exactly, so the article's figure may be rounded or may exclude BN/COIN parameters.
- Feature scaling matches v5: MinMax fitted on the training split. v5 maps NaN to 0, but NaN rows are already discarded
  for the morph/demo features. The only NaNs left are in the related-work features (`rich`, XGBoost), and those are
  imputed with train medians.
- Ensembles use 3× the parameters of one model. The "Seeds" column is the fair single-model comparison.
