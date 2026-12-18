# [22] Chowdhury et al. 2020 — GPR / ensemble trees on 107 PPG + demographic features

M. H. Chowdhury et al., *Estimating blood pressure from the photoplethysmogram signal and demographic features
using machine learning techniques*, Sensors 20 (11), 3127, 2020. PDF: `papers/article6_ref22.pdf`

**Status: fully replicated** (MATLAB Regression Learner re-implemented with scikit-learn).

## Original method

| Step | Paper |
|---|---|
| Data | PPG-BP (Guilin), 2.1-s segments at 1 kHz; SQI selection leaves 222 signals / 126 subjects; HR from the dataset |
| Split | 10-fold CV over signals (not by subject) |
| Pre-processing | z-score → 6th-order Butterworth IIR zero-phase low-pass 25 Hz → polynomial baseline removal |
| Fiducials | notch: line from the systolic to the diastolic peak, subtract it, argmin, refine in a 50-ms window; foot from an APG zone of interest |
| Features (107) | 24 time-domain, 17 width, 16 PPG′/PPG″, 18 demographic-time (e.g. height/ΔT), 16 FFT (peaks, band areas 0–2 / 2–5 Hz, fmax energy ratio), 10 statistics, 6 demographic (height, weight, gender, age, BMI, HR) |
| Feature sets | literature features (1–24, 42–58), all, ReliefF, mRMR (fscmrmr), CFS |
| Models | 19 Regression-Learner models; GPR and ensemble trees reported, default (Table 10) and Bayesian-optimised (30 iterations, Table 11) |
| Reported (best: optimised GPR + ReliefF) | SBP 3.02 (RMSE 6.74, R 0.95), DBP 1.74 (RMSE 3.59, R 0.96) mmHg |

## Replication on the CNN-COIN data

| Aspect | Here | Note |
|---|---|---|
| Data / split / evaluation | identical to CNN-COIN | |
| Pre-processing | as in the paper; polynomial degree 3 | the degree is not reported |
| Notch | the paper's line-subtraction + 50-ms refinement | the diastolic peak comes from the visible maximum or a derivative fallback |
| Per-cycle features | the median over all cycles of the 10-s segment | the paper does not say how its ~2 cycles were combined |
| HR | 60 / median peak-to-peak interval from the PPG | PulseDB has no separate HR value |
| FFT | the whole segment; "first three peaks" = the first three spectral peaks ≥ 5 % of the maximum, in frequency order | |
| Feature selection | fitted on **training patients only**; ReliefF = RReliefF (k = 10, σ = 50, as MATLAB); mRMR = MIQ with binned MI; CFS = Hall merit, greedy forward with its own stop | Table 9 of the paper does not give per-target sizes, so k ∈ {5, 10, 15, 20, 30} for ReliefF/mRMR is chosen on validation RMSE |
| GPR "presets" | best of SE, Matérn 5/2, exponential, RQ (isotropic), standardised | the Regression-Learner GPR presets |
| GPR "optimized" | 5 kernels × {isotropic + standardised, isotropic raw, ARD + standardised} = 15 configurations; kernel scale(s) and σ by marginal likelihood | stands in for 30 Bayesian-optimisation iterations; standardisation is redundant for ARD |
| GPR fitting | hyper-parameters on a 2000-segment training subset (800 for ARD), L-BFGS capped at 60 iterations, then an exact solve on all 8,391 training segments | keeps 15 × 3 × 2 GPR searches tractable on a CPU (an uncapped 15-feature ARD fit took > 10 min) |
| Ensemble presets | LSBoost (30, lr 0.1, min leaf 8, ≤ 20 splits) and bagged trees (30, min leaf 8) | MATLAB defaults |
| Ensemble optimised | 30 random draws of {method, #learners 10–500, lr 1e-3–1, min leaf, #predictors} | the MATLAB search ranges |
| Selection criterion | patient-level **validation RMSE** | the paper's main criterion was RMSE |

Headline: **optimised GPR + ReliefF** (the paper's best pipeline).

## Run

```bash
env/bin/python -m related_works.ref22_chowdhury2020_gpr.run    # 1–3 h (GPR searches)
```

Outputs: `results/<target>/<model>_<featureset>_<presets|optimized>/` and `results/summary.csv`;
`results/selected_features.json`.
