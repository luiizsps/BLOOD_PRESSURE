# [19] Tang et al. 2022 — W-Net (subject-based ABP reconstruction)

Q. Tang, Z. Chen, R. Ward, C. Menon, M. Elgendi, *Subject-based model for reconstructing arterial blood
pressure from photoplethysmogram*, Bioengineering 9 (8), 402, 2022. PDF: `papers/article3_ref19.pdf`

**Status: NOT replicated: attempted, then dropped.** The model is two concatenated U-Nets (about 2 M
parameters) that reconstruct the ABP waveform. It needs (1) ABP waveforms as targets, which are not
available locally (see ref18), and (2) a subject-based protocol that trains on the first 80 % of every
test subject's recording. Under the patient-disjoint CNN-COIN split, (2) is impossible by definition.
Re-implementing it without both would not be W-Net's method.

## Method details (from the paper)

| Item | Detail |
|---|---|
| Data | MIMIC-II (UCI) records with ABP max ≤ 200 mmHg (2,064 records); only the **first 500 records** are used |
| Split | **within each record (subject-based)**: the first 80 % of the segments of a record are used for training and the last 20 % for testing, so every test subject is also a training subject |
| Pre-processing | scaling; 8.2-s segments; the test segments are stitched to give a continuous reference ABP |
| Model | W-Net: U-Net encoder + U-Net decoder with 1D convolutions, BN and LeakyReLU; Adam optimiser |
| Reported | SBP 2.60 ± 1.89, DBP 1.45 ± 1.33 mmHg (MAE ± SD); waveform RMSE ≈ 3 mmHg |

## Comparability notes

The model is a **personalised (subject-calibrated)** reconstruction: every test subject contributes
training data. That is a different task from the calibration-free, patient-independent estimation
evaluated for CNN-COIN, so its errors cannot be compared directly with patient-level hold-out errors.
