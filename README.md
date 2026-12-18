# BLOOD_PRESSURE

Code for the article *Cuffless Blood Pressure Estimation from Photoplethysmography Signals Using a Hybrid CNN-WNN
Architecture*.

The proposed model, **CNN-COIN**, estimates systolic (SBP) and diastolic (DBP) blood pressure from a 10-second PPG
segment. A small 1-D CNN summarises the waveform, and COIN, a weightless neural network layer, combines that summary with
hand-crafted PPG features. The final model uses no demographic data.

## Results

Test set of 375 patients, none of them seen in training. Patient-level metrics, in mmHg:

| | SBP | DBP |
|---|---|---|
| MAE | 9.48 | 6.64 |
| RMSE | 12.36 | 8.33 |
| ME ± STD | −0.77 ± 12.33 | −0.90 ± 8.28 |
| R² | 0.120 | 0.091 |
| AAMI (\|ME\| ≤ 5, SD ≤ 8) | not met | not met |
| BHS grade | D | C |

Compared with the related works, re-trained on the same data and patient split:

- **SBP:** CNN-COIN has the lowest MAE, but its advantage over the closest methods is not statistically significant.
- **DBP:** no difference from a related work is significant; some have a slightly lower MAE.

Full comparison and ablation: [`cnn_coin_final/results/comparison.md`](cnn_coin_final/results/comparison.md).

## Structure

| Folder | Content |
|---|---|
| [`cnn_coin_final/`](cnn_coin_final/README.md) | The article's final model: training, inference, comparison and figures |
| [`experiments/`](experiments/README.md) | Input configurations, XGBoost and blends tried before choosing the final model |
| [`related_works/`](related_works/README.md) | Replications of the related works, plus the shared data loading, split and metrics |

## Data

PulseDB (VitalDB subset), 10-s PPG segments at 125 Hz: 13,795 manually selected segments from 2,503 patients, split by
patient into 1,753 train, 375 validation and 375 test.

## What is not in the repository

Git tracks only Python and Markdown files (see `.gitignore`), so a fresh clone **cannot run as is**. It also needs:

- **`SQI/`**, at the repository root: the labelled data (`subsets/*_labelled.npz`), `load_data.py`, the COIN library
  (`mlcoin_lib/`), `plot_patient_predictions.py` and the reference results (`results_final/`).
- **Generated files**: trained models, feature caches, and result CSV/JSON files. The scripts produce them when run.

## Running

The code uses Python with NumPy, pandas, SciPy, scikit-learn, TensorFlow, XGBoost, PyWavelets, Matplotlib, Pillow and
joblib. Run everything from the repository root, in this order when starting from scratch:

```bash
# 1. Check the data and the patient split
python -m related_works.common.data

# 2. Related works (these also create the feature caches used below)
python -m related_works.ref21_nishan2024_svr.run
python -m related_works.ref22_chowdhury2020_gpr.run
python -m related_works.ref24_samimi2023_ann.run
# remaining replications (needed by cnn_coin_final.compare): see related_works/README.md

# 3. Experiments
python -m experiments.run_cnn_coin
python -m experiments.run_xgboost
python -m experiments.compare

# 4. Final model
python -m cnn_coin_final.train
python -m cnn_coin_final.predict
python -m cnn_coin_final.compare
python -m cnn_coin_final.figures
```

Some of these take hours; `related_works/README.md` lists approximate times. GPU training is not bit-exact, so retrained
models will differ slightly from the reported ones.
