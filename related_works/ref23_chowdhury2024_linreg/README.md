# [23] Chowdhury et al. 2024 — linear regression on 4 statistical PPG features (FPGA)

A. Chowdhury, D. Das, A. B. M. Eldaly, R. C. C. Cheung, M. H. Chowdhury, *Photoplethysmogram-based heart rate
and blood pressure estimation with hypertension classification*, IPEM-Translation 9, 100024, 2024.
PDF: `papers/article7_ref23.pdf`

**Status: fully replicated** (software model; the FPGA implementation itself is not relevant to accuracy).

## Original method

| Step | Paper |
|---|---|
| Data | PPG-BP (Guilin), 219 subjects, 2.1-s segments at 1 kHz; skewness SQI ≥ 0.8 leaves 331 recordings / 153 subjects |
| Split | **random 80/20 split of recordings** (segment level; the same subject can appear in both sets) |
| Pre-processing | normalisation by a divider block; FIR low-pass, order 81, cut-off 15 Hz |
| Features | screened sum, mean, absolute energy, RMS, variance, SD, skewness and kurtosis; kept **mean, variance, absolute energy (Σx²), RMS** |
| Model | multiple linear regression `y = b0 + Σ bi·xi`, one model per target (5 coefficients) |
| Reported | SBP 4.75 ± 2.78, DBP 3.34 ± 2.60 mmHg |

## Replication on the CNN-COIN data

| Aspect | Here | Note |
|---|---|---|
| Data / split / evaluation | identical to CNN-COIN (`common/data.py`, `common/evaluation.py`) | patient-disjoint; test = 375 patients |
| Normalisation | none extra: the PulseDB segments are already min-max scaled to [0, 1] | equivalent to dividing by the maximum |
| Filter | `firwin(82 taps, 15 Hz)` at 125 Hz, delay compensated | the same order and cut-off as the paper |
| Features | the paper's 4 (headline) and all 8 screened statistics (variant) | |
| Model | `sklearn.linear_model.LinearRegression` | identical |

Note: on amplitude-normalised segments, RMS² = variance + mean² and AE = N·RMS², so the four features are
strongly collinear (effectively 2 degrees of freedom). This is inherent to the paper's feature set.

## Run

```bash
env/bin/python -m related_works.ref23_chowdhury2024_linreg.run     # ~30 s
```

Outputs are written to `results/<sbp|dbp>/<config>/`: the metric CSVs (same format as `SQI/results_final`),
the predictions, `standards.csv` (AAMI/BHS), `model.joblib` and `plots/`. `results/summary.csv` holds every
configuration, and `features.csv.gz` holds the extracted features.
