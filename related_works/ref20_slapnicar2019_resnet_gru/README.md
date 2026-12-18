# [20] Slapničar et al. 2019 — spectro-temporal ResNet (+ classical RF baseline)

G. Slapničar, N. Mlakar, M. Luštrek, *Blood pressure estimation from photoplethysmogram using a
spectro-temporal deep neural network*, Sensors 19 (15), 3420, 2019. PDF: `papers/article4_ref20.pdf`

**Status: replicated** (both the deep model and the classical baselines).

* **Deep model** (`run_resnet.py`, Keras on the GPU): the spectro-temporal ResNet + GRU **without
  personalisation**. Its reported 9.43 / 6.88 mmHg uses personalisation, where 20 % of each test
  subject's data fine-tunes the network. That is not calibration-free like CNN-COIN, so it is not run.
  Without personalisation the paper reports 15.41 / 12.38 mmHg.
* **Classical baselines** (`run.py`): the *dummy* regressor (mean of training) and the *Random Forest on
  per-cycle features* from the paper's Table 2.

## Deep model (`run_resnet.py`)

Sources: the paper (§2.3.1, Fig. 6) and the authors' Keras code
(github.com/gslapnicar/bp-estimation-mimic3, `models/models.py`, `raw_signals_deep_ResNet`). Where they
disagree, the paper is followed.

| Aspect | Used | Source |
|---|---|---|
| Input | 5-s windows (625 samples) of PPG, PPG', PPG''; 2 non-overlapping windows per 10-s segment; z-score → band-pass 0.5–8 Hz → Hampel; each channel z-scored per window | paper |
| ResNet stack (per input) | **5** blocks × 3 (Conv1D 'same' → BN → ReLU), kernels 8/5/5, filters 32, 64, 64, 64, 64, 1×1-conv shortcut, AvgPool(2, stride 1) | number of blocks: paper (the code has 4); the rest: code |
| Spectro-temporal block | |STFT| in dB, DFT 64, hop 64 (9 × 33), per-sample normalised → GRU(64) | DFT/hop: code (kapre); the GRU: paper |
| Fusion | concatenated ResNet outputs → GRU(65); concatenated spectral GRUs; both → Dense 32 (ReLU, L2 1e-3) → Dropout 0.25 → Dense 32 → Dropout 0.25 → Dense(2, ReLU) | code |
| Training | RMSprop, lr 1e-4, decay 1e-4, **MAE** loss, batch 256, ≤ 20 epochs, early stopping (patience 3) on the validation patients | paper (the code uses MSE) |
| Batch | 32 × 8 with gradient accumulation = effective 256 | batch 256 and 128 run out of memory on the 2-GB MX350; 64 ran out in epoch 2 |
| Output bias | initialised to the training means of SBP/DBP | needed: a ReLU output in mmHg with lr 1e-4 cannot climb from 0 to ~120 in 20 epochs |
| Parameters | 1,004,619 (PPG-only variant: 345,739) | |
| Result | test SBP 9.67 ± 0.12, DBP 6.56 ± 0.07 MAE (3 seeds); PPG-only 10.24 / 6.96 | every run used all 20 epochs (the paper's cap), about 2 h each on the MX350 |
| Variants | `ResNet_PPG_d1_d2` (headline, 3 seeds) and `ResNet_PPG` (raw PPG only, 1 seed) | the paper's Table 2 rows |

```bash
env/bin/python -m related_works.ref20_slapnicar2019_resnet_gru.run_resnet   # GPU: ~2–5 h
```

Outputs: `results_resnet/<target>/<config>/seed<k>/`, `results_resnet/summary*.csv` and
`results_resnet/headline.json`.

## Original classical pipeline

| Step | Paper |
|---|---|
| Data | MIMIC-III, 510 subjects with ≥ 10 min of PPG + ABP |
| Pre-processing | z-score → 4th-order Butterworth band-pass 0.5–8 Hz → Hampel filter (window 7, 3 σ); flat-line removal |
| Segmentation | Elgendi et al. peak/valley detector; one instance per cardiac cycle |
| Features (Table 1, 28 per cycle) | Tc, Ts, Td, Tsteepest, TdiaNotch, TSysToDiaNotch, TdiaToEnd, systolic/diastolic amplitude ratio; three largest Welch-PSD peaks (magnitude + frequency); FFT energy; FFT entropy; 10-bin FFT-magnitude distribution 0–62.5 Hz; skewness; kurtosis |
| Model | scikit-learn `RandomForestRegressor`, default settings, 100 trees; separate SBP / DBP models |
| Validation | leave-one-subject-out (LOSO) |
| Reported (LOSO, no personalisation) | RF on features: SBP 18.34, DBP 13.86 MAE (dummy on cycles: 19.17 / 10.22); ResNet on raw PPG + derivatives: 15.41 / 12.38 (dummy on 5-s windows: 19.66 / 10.64) |

## Replication on the CNN-COIN data

| Aspect | Here | Note |
|---|---|---|
| Data / split / evaluation | identical to CNN-COIN | the split is also subject-independent, like LOSO |
| Pre-processing | as in the paper, zero-phase filtering (`features.py`) | PulseDB has no flat lines left after QC |
| Dicrotic notch | 2nd peak of PPG'; if absent, the point where PPG' is closest to 0 between the systolic peak and the cycle end | exactly the paper's rule |
| Instances | 138,180 cycles (median 10 per segment) labelled with their segment's SBP/DBP | the paper also labels per cycle |
| Model | `RandomForestRegressor(n_estimators=100, random_state=0)`, other settings default | the scikit-learn defaults are what the paper used |
| Segment prediction | mean of the segment's cycle predictions; then per-patient mean | needed for a per-segment / per-patient score |

Note: the default forest grows full-depth trees. That is about 14 M stored values per target (the
`model.joblib` files are about 156 MB each).

## Run (classical baselines)

```bash
env/bin/python -m related_works.ref20_slapnicar2019_resnet_gru.run     # ~3 min
```

Outputs: `results/<target>/{Dummy,RF_features}/` and `results/summary.csv`; cycle features in
`cache/cycle_features.csv.gz`.
