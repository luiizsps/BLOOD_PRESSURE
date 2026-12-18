# [21] Nishan et al. 2024 — SVR / RFR / DTR / KNR on PPG characteristic features with CFS / ReliefF

A. Nishan et al., *A continuous cuffless blood pressure measurement from optimal PPG characteristic features
using machine learning algorithms*, Heliyon 10, e27779, 2024. PDF: `papers/article5_ref21.pdf`

**Status: fully replicated** (all 4 regressors × 3 feature sets, with the paper's and with re-tuned
hyper-parameters).

## Original method

| Step | Paper |
|---|---|
| Data | PPG-BP (Guilin), 2.1-s finger PPG at 1 kHz; skewness SQI leaves 218 signals / 125 subjects |
| Split | 80/20 by ID, plus 10-fold CV; the reported test scores are per signal (the paper's Table 11 lists "cross-validation (PP)") |
| Pre-processing | min-max normalisation (Eq. 2) → 7th-order low-pass Butterworth (cut-off not reported) |
| Cycle selection | Algorithm 1: cycles between consecutive minima; valid if x > y and the notch lies above the start/end minima; best cycle = valid cycle with the largest systolic amplitude |
| Features | 46 from the best cycle: 21 PPG, 8 PPG′, 11 PPG″, 6 FFT (Table 2), plus age and gender = 48 |
| Selection | CFS (15 SBP / 16 DBP features) and ReliefF (15 / 15) |
| Models (Table 5) | SVR (RBF, C = 100, ε = 0.1); RFR (150 trees, MAE criterion, depth 13); DTR (MAE criterion, depth 12, min leaf 17, min split 5); KNR (k = 51, leaf 45, Euclidean). Grid search for hyper-parameters |
| Reported (best: SVR + ReliefF) | SBP 2.49 ± 7.82 (R² 0.93), DBP 1.43 ± 4.02 mmHg |

## Replication on the CNN-COIN data

| Aspect | Here | Note |
|---|---|---|
| Data / split / evaluation | identical to CNN-COIN | |
| Low-pass cut-off | 10 Hz, zero-phase | not reported in the paper; PulseDB PPG is already band-limited to ≈ 8 Hz |
| Algorithm 1 | implemented; when no cycle is valid (no visible diastolic peak: **40 % of segments**), the cycle with the largest systolic peak is used, with derivative-based notch/diastolic points | VitalDB finger PPG often lacks a diastolic peak; flagged in `cache/features.csv.gz` (`fallback_cycle`) |
| Undefined points (VPG e1/l1, APG l2) | l1 = l2 = cycle onset; e1 = first VPG local maximum after b1; e2 = first APG local maximum after b2 | the paper's Figs. 10–11 are not described in text |
| FFT features | the three largest spectral peaks of the 10-s segment | a single cycle has 1.25-Hz resolution |
| Feature selection | fitted on **training patients only**; the paper's subset sizes; ReliefF = RReliefF (k = 10); CFS = Hall merit, greedy forward | the paper applied selection to all data (leak) |
| Scaling | median imputation + standardisation fit on train | needed for SVR/KNR, unspecified in the paper |
| Hyper-parameters | `paper` = Table 5 values; `tuned` = small grid around them, best patient-level **validation** MAE | the paper's grid search, with the validation patients instead of 10-fold CV |

Headline: **SVR + ReliefF, tuned** (the paper's best pipeline). Selected features and ReliefF weights:
`results/selected_features.json`.

## Run

```bash
env/bin/python -m related_works.ref21_nishan2024_svr.run     # ~1 h (the MAE-criterion forests dominate)
```

Outputs: `results/<target>/<model>_<featureset>_<paper|tuned>/` and `results/summary.csv`.
