# [17] Mahardika et al. 2023 — CNN-LSTM with grid-search hyper-parameter optimisation

N. Q. T. Mahardika, Y. N. Fuadah, D. U. Jeong, K. M. Lim, *PPG signals-based blood-pressure
estimation using grid search in hyperparameter optimization of CNN–LSTM*, Diagnostics 13 (15), 2566, 2023.
PDF: `papers/article1_ref17.pdf`

**Status: replicated** (Keras, trained on the GPU, 3 seeds). The paper's grid search with 5-fold CV over
5 optimisers × 4 learning rates × 3 batch sizes was **not** re-run, because of compute. Its winning settings
are used instead, and the other optimiser of the winning pair is reported as a variant.

## Original method

| Item | Detail |
|---|---|
| Data | MIMIC-III (55 subjects), PPG + ABP at 125 Hz; 75,226 segments (60,180 train / 12,030 val / 15,045 test) |
| Split | **segment-level** hold-out (the same subjects appear in train and test); 5-fold CV for model selection |
| Pre-processing | 8-level db4 DWT (9 sub-bands) against baseline drift and artefacts; windows of 2 systolic peak-to-peak cycles with 1 cycle of overlap, spline-interpolated to 200 samples; BP outside 80–200 / 40–120 mmHg removed |
| Model (Fig. 7) | Conv(8,2,1), Conv(16,4,1), MaxPool(2,2), Conv(32,6,1), Conv(32,8,2), Conv(64,10,2), MaxPool(2,2), "Flatten (128)", Dropout 0.1, LSTM(32), Dropout 0.1, FC 32, FC 16; ReLU; one network per target; MSE loss |
| Grid-search winners (§3.1) | SBP: Adadelta, lr 0.001, batch 64. DBP: RMSprop, lr 0.001, batch 64 |
| Reported (Table 2, "Proposed work, CNN + LSTM") | SBP 3.64 ± 7.04, DBP 2.39 ± 3.79 mmHg (MAE ± SD). The abstract gives the inconsistent "7.89 ± 3.79 and 5.34 ± 2.89" |

## Replication on the CNN-COIN data (`run.py`)

| Aspect | Here | Note |
|---|---|---|
| Data / split / evaluation | identical to CNN-COIN (patient-disjoint; 375 test patients) | |
| DWT | db4, 8 levels; A8 (< 0.24 Hz, baseline) and D1–D2 (> 15.6 Hz) zeroed | the paper does not say which sub-bands it removed |
| Windows | systolic peaks → [p_i, p_i+2], step of one peak; cubic spline to 200 samples; min-max per window | 137,395 windows, median 10 per segment. Our windows are often longer than 200 samples, so they are also *down*-sampled |
| BP-range filter | applied to **training** windows only (0.9 %); test untouched | |
| Layer tuple | read as (filters, kernel, stride), 'valid' padding: gives an (8 × 64) feature sequence into the LSTM | "Flatten (128)" cannot be matched exactly; the LSTM needs a sequence, so the conv output is passed as a sequence |
| Parameters | **46,441** | the CNN-COIN paper's table lists 109k for this model; the paper itself gives no count, and Fig. 7 read literally gives 46k |
| Targets | standardised with the training mean/SD | not stated; needed for Adadelta at lr 1e-3 |
| Training | max 100 epochs, early stopping (patience 10) on the validation patients, best weights restored | the paper does not report epochs |
| Segment / patient estimate | mean of window estimates, then the per-patient mean (as CNN-COIN) | |

Configurations: `CNN_LSTM_Adadelta` (the paper's SBP winner) and `CNN_LSTM_RMSprop` (the paper's DBP winner),
both run for both targets, seeds 0, 1, 2. The **headline is selected on validation MAE**, mirroring the
paper's grid search. Adadelta at lr 1e-3 barely moves in 100 epochs on our data: the standardised val
loss goes from 1.047 to 0.990, which is nearly a constant prediction. RMSprop is therefore selected for
**both** targets. The seed with the median validation MAE is used for the paired tests.

## Why the original numbers are optimistic

The original split is per segment, so test segments come from subjects seen in training. With only 55
subjects, the model can memorise subject-specific BP levels. Here the split is by patient.

## Run

```bash
env/bin/python -m related_works.ref17_mahardika2023_cnn_lstm.run     # GPU (MX350): ~1–3 h
```

Outputs: `results/<target>/<config>/seed<k>/` (the usual metric CSVs, `model.keras`, `history.csv`,
`train_info.json`), `results/summary.csv`, `results/summary_per_seed.csv` and `results/headline.json`;
windows cached in `cache/windows.npz`.
