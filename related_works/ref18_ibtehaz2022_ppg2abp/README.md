# [18] Ibtehaz et al. 2022 — PPG2ABP

N. Ibtehaz et al., *PPG2ABP: Translating photoplethysmogram (PPG) signals to arterial blood pressure (ABP)
waveforms*, Bioengineering 9 (11), 692, 2022. PDF: `papers/article2_ref18.pdf`

**Status: NOT replicated: attempted, then dropped because the training data does not exist locally.**
This is a two-stage, fully convolutional waveform-to-waveform network (about 22 M parameters). It is
supervised with the **ABP waveform** of every window. The CNN-COIN data (`SQI/preprocessed/pulsedb_all.npz`,
`SQI/subsets/*.npz`) only stores PPG, SBP/DBP labels and features, and the raw PulseDB files with
`ABP_Raw` are no longer on disk. Training on SBP/DBP alone would be a different model, not PPG2ABP.
Compute is also tight: a 22 M-parameter 1D U-Net + MultiResUNet on 1024-sample windows does not fit
a useful batch in the available 2-GB GPU (MX350). Even the 1 M-parameter Slapničar ResNet only fits
batch 64.

To replicate it later: download the PulseDB VitalDB subset again (with ABP), map the 13,795 segments
through `original_index`, and train on the same split.

## Method details (from the paper)

| Item | Detail |
|---|---|
| Data | UCI "Cuff-less BP" set (MIMIC-II derived, 942 patients, 12,000 records); 127,260 episodes of 8.192 s (1024 samples at 125 Hz) |
| Split | the last 25 % of records (3,000) are the test set; the authors argue this is patient-disjoint because records are stored per patient in sequence, but the split is not explicitly by patient ID |
| Pre-processing | wavelet denoising (10 levels, db8); min-max scaling |
| Model | (1) *Approximation network*: deeply supervised 1D U-Net, producing a coarse ABP waveform; (2) *Refinement network*: 1D MultiResUNet. SBP / DBP / MAP are read from the predicted ABP waveform |
| Reported | ABP waveform MAE 4.604 mmHg; SBP 5.73 ± 9.16, DBP 3.45 ± 6.15 mmHg; BHS grade A (DBP, MAP), B (SBP) |

## Comparability notes

* The model predicts the whole ABP waveform, not segment-level SBP/DBP values. Training it needs the
  ABP waveform as a target, which the CNN-COIN data pipeline does not keep (only segment SBP/DBP
  labels are stored in `SQI/subsets`).
* Patient independence is only approximate (record-order split).
