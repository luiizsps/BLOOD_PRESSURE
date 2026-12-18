# Final CNN-COIN model (the article's model)

This folder holds the model now reported in `papers/our_work/paper.tex`, together with the code and results behind every
number the article gives for it.

## Model

| | |
|---|---|
| Signal input | 10-s PPG segment, 1250 samples at 125 Hz, z-scored per segment |
| CNN | input BN → 4 × (Conv1D 'same' → ELU → MaxPool 2 → BN), filters 64/32/16/16, kernels 15/7/5/5 → GAP → Dropout 0.3 → tanh (16-d) |
| Hand-crafted input | 7 mPTP morphology features + 10 related-work (RW) features, NaN → training median, MinMax [0, 1] fitted on training patients |
| COIN | 33 inputs × 8-bit thermometer (264 bits) → 32 tuples × 4 bits, binary ω ∈ {−1, +1} (STE, threshold 0.25; the `ternary_ste` option of mlcoin_lib is implemented as binary), bounded linear output [min(y)−5, max(y)+5] |
| Training | Adam 1e-3, Huber δ=10, batch 64, ≤ 100 epochs, ReduceLROnPlateau (×0.5, patience 10), EarlyStopping 20 (best weights) |
| Parameters | training: 54,150 (CNN 19,780; COIN 34,370 = soft mapping W_map 33,792 + minterm table 64 + ω 512 + α, β). **Deployed: 20,294** (CNN 19,780 + 512 binary ω + α, β; W_map hardens to 128 wire indices) |
| Demographics | **not used** |
| Reported run | one run per target, random seed 42 |

The 10 RW features are chosen by RReliefF on the training patients only, from 143 candidates: Chowdhury 2020 [22] (84),
Nishan 2024 [21] (46) and Samimi 2023 [24] IBI dynamics (13). Every demographic or demographic-derived feature is removed
from the pool before selection. The selection differs per target (`selected_features.json`):

| SBP | DBP |
|---|---|
| nishan f_3rd, f_base, f_2nd, \|s_2nd\|, \|s_base\| (spectral harmonics) | chowdhury (tb1−tb2)/tpp, peak1/peak3, median, W25/tpi, (ta1−ta2)/tpp |
| chowdhury (tb1−tb2)/tpp, peak1/peak3, W75/tpi, W25/tpi, z/(tpi−t2) | nishan f_3rd, f_base, f_2nd, tb1, x |

## Hard (logic-only) inference

The COIN layer extracted with `SQI/mlcoin_lib/mlcoin_extract_numpy.py` has a one-hot mapping and binary ω. It reproduces the
Keras predictions exactly (max |Δ| = 0), so the reported metrics are those of the deployable weightless model.

## Results (test, 375 patients, patient-level, mmHg)

| | SBP | DBP |
|---|---|---|
| MAE | **9.48** | **6.64** |
| RMSE | 12.36 | 8.33 |
| STD | 12.33 | 8.28 |
| ME | −0.77 | −0.90 |
| R² | 0.120 | 0.091 |
| AAMI (ME ≤ 5, SD ≤ 8) | ✗ (SD) | ✗ (SD 8.28, narrowly) |
| BHS (≤5/10/15 mmHg) | D (34.4/64.0/79.7 %) | C (45.6/76.5/91.7 %) |
| Previous article model (PPG + morph + demo) | 9.52 | 6.49 |

`results/comparison.md` holds the full comparison: every replicated related work, the previous model, and the input
ablation, each with ΔMAE, a 95 % patient-bootstrap CI (5,000 resamples) and a Wilcoxon p-value.

Summary vs the related works (positive ΔMAE means this model is better):
- **SBP:** this model has the lowest MAE.
  - It is significantly better than Samimi (+1.02), Chowdhury 2024 (+1.08) and the training mean (+1.14).
  - Against Chowdhury 2020 and Nishan (+0.5) the CI excludes 0, but the Wilcoxon p is about 0.08.
  - Against the ResNet+GRU, the CNN-LSTM and the RF the differences are not significant.
- **DBP:** no difference is significant.
  - The GPR, SVR, ResNet and RF are 0.12–0.19 mmHg better.
  - The CNN-LSTM, linear regression and ANN are 0.08–0.32 mmHg worse.
- **Caveat on DBP:** the previous model with demographics (6.49) and the PPG-only network (6.50) have a lower DBP
  MAE than this model; the PPG-only gap is significant (p = 0.019).

## Files

| Path | Content |
|---|---|
| `pipeline.py` | Configuration, RW feature selection, preprocessing (fit/apply) |
| `train.py` | Trains or reloads the 2 models (SBP, DBP); writes `models/<target>/preprocessing.json` |
| `features.py` | Computes the 10 RW features from raw PPG (self-test: 100 % identical to the training caches) |
| `predict.py` | `load(target)` / `predict(model, prep, ppg, features)`; the self-test reproduces the stored predictions exactly |
| `compare.py` | Comparison with the related works, the previous model and the ablation; writes the LaTeX tables |
| `figures.py` | The article's figures (`figures/scatter_*.jpeg`, `figures/learning_curves.jpeg`) |
| `selected_features.json` | The 10 RW features per target |
| `models/<target>/seed42/` | `model.weights.h5`, `history.csv`, metrics CSVs, `patient_predictions_test.csv`, `pred_all.npy`, `train_info.json` |
| `results/` | `final_metrics.csv`, `comparison.csv/.md`, `table_results.tex`, `table_replication.tex`, `table_ablation.tex` |

The runs in `models/` are copies of `experiments/results/cnn_coin/<target>/rich_no_demo/seed42`: the `rich_no_demo`
configuration of the experiments.

## Reproduce

```bash
env/bin/python -m cnn_coin_final.train      # reloads the stored runs (add --force to retrain, about 8 min per run on the MX350)
env/bin/python -m cnn_coin_final.predict    # self-test of the inference path
env/bin/python -m cnn_coin_final.compare    # comparison and LaTeX tables
env/bin/python -m cnn_coin_final.figures    # figures
```

Dependencies inside the repo:
- `experiments/cnn_coin.py`: the model, a port of `SQI/train_ppg_cnn_coin_v5.py`.
- `experiments/common.py`: the feature table.
- `related_works/common`: data loading, split verification, metrics, RReliefF.
- The feature caches of `related_works/ref21`, `ref22` and `ref24`, produced by their `features.py`.
- `SQI/mlcoin_lib` (COIN).
- `SQI/plot_patient_predictions.py` (scatter plots).

The 7 morphology features come precomputed in `SQI/subsets/*_labelled.npz`.
GPU retraining is not bit-exact, so a `--force` run will differ slightly from the stored one.
