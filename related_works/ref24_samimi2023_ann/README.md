# [24] Samimi & Dajani 2023 — calibration-free ANN on PPG morphology + cardiovascular dynamics

H. Samimi, H. R. Dajani, *A PPG-based calibration-free cuffless blood pressure estimation method using
cardiovascular dynamics*, Sensors 23 (8), 4145, 2023. PDF: `papers/article8_ref24.pdf`

**Status: replicated.** The networks are small fully connected MLPs on 7 + 7 tabular features
(about 23 k parameters). They train in seconds on a CPU with scikit-learn, so this is not waveform
deep learning. The paper's LSTM/GRU variants (Table 5) are not replicated.

## Original method (final model, paper §3.3, Fig. 10)

| Step | Paper |
|---|---|
| Data | UCI/MIMIC-II, 200 patients (8–10-min recordings) + 25 never-seen test patients; reference BP = per-patient mean |
| Morphology features | 7 mPTP (mean point-to-point) features: cardiac period, diastolic time, diastolic width at 25 % and 75 %, sum of systolic + diastolic width at 33 % and 75 %, diastolic/systolic width ratio at 10 % |
| Dynamics features | 7 IBI features: SDNN, PRVTi, TINN, LF, HF, α1, α2; IBIs from PPG **peaks** for SBP and **troughs** for DBP (peaks/troughs from a modified Pan–Tompkins detector) |
| Stage 1 | morphology sub-network: 7 → 70 → 100 → 150 (sigmoid) → [SBP, DBP] (linear) |
| Stage 2 | per target: [7 IBI features + stage-1 estimate] → 10 (sigmoid) → 1 (linear); Bayesian-regularisation back-propagation |
| Validation | leave-one-patient-out for development (85/15 early-stopping split inside the training data); final model trained on the 200 and tested on 25 new patients |
| Reported | 25 new patients: SBP 7.41 ± 10.40 (ME −4.02), DBP 3.32 ± 4.89 (ME −0.31) mmHg |

## Replication on the CNN-COIN data

| Aspect | Here | Reason |
|---|---|---|
| Data / split / evaluation | identical to CNN-COIN | fair comparison |
| Morphology features | the **pre-computed `morph_features` of the CNN-COIN pipeline** | CNN-COIN took exactly this 7-feature mPTP set from this paper, so both models see identical morphology inputs |
| IBI features | recomputed from each 10-s segment (`features.py`): peaks → SBP and troughs → DBP, as in the paper | |
| α2 | **omitted** | needs 16–64-beat boxes; a 10-s segment has ≤ 26 beats |
| α1 | DFA with boxes 4 … min(16, N/2); undefined (NaN, then median-imputed) for 64 % (peaks) / 47 % (troughs) of segments | too few beats |
| LF/HF | Lomb–Scargle power of the IBI series | defined, but physiologically meaningless over 10 s (LF needs ≥ 25 s) |
| Stage-1 network | `MLPRegressor((70,100,150), logistic)`, Adam, early stopping on 15 % of the training rows | the same architecture; MATLAB's LM solver is not available |
| Stage-2 network | `MLPRegressor((10,), logistic)`, L-BFGS, L2 penalty α ∈ {1e-4 … 10} chosen on the validation patients | approximates Bayesian regularisation |
| Stage-1 → stage-2 on train | **out-of-fold** stage-1 estimates (5-fold GroupKFold by patient) | stops stage 2 from learning on in-sample, overfit stage-1 outputs |
| Scaling | inputs → [−1, 1], targets standardised | MATLAB `mapminmax` / `mapstd` defaults |
| Seeds | 5 seeds (0–4); mean ± SD reported; the median-validation seed is used for paired tests | ANN training is stochastic |

Variants reported (paper Table 5 analogues):

* `morph_MLP` – stage 1 alone
* `IBI_ANN` – IBI features only
* `cascade` – the proposed model (**headline**)

The paper's 25 test patients were scored on long recordings averaged per patient. Here, per-segment
predictions are averaged per patient, which is the same aggregation CNN-COIN uses.

## Run

```bash
env/bin/python -m related_works.ref24_samimi2023_ann.run       # ~10–40 min depending on CPU load
```

Outputs: `results/<target>/<variant>/seed<k>/` (metrics, predictions, `standards.csv`, `model.joblib`);
`results/summary.csv` (mean/SD over seeds), `results/summary_per_seed.csv`, and
`cache/ibi_features.csv.gz` (cached features).
