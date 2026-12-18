"""
Shared data access for every related-work replication.

Guarantees that each replicated method sees *exactly* the same data as the
proposed CNN-COIN model (SQI/train_ppg_cnn_coin_v7.py → SQI/results_final):

  * the same 16 manually-labelled PulseDB/VitalDB subsets (SQI/subsets/*_labelled.npz)
  * the same quality filter (manual_label == 1, finite PPG / dyn / morph)
  * the same patient-stratified split: test = 15 % of patients with the MOST
    segments, remaining patients shuffled (seed 42) into train (70 %) / val (15 %)

The loader functions from SQI/load_data.py are imported directly, and the split
is a line-by-line port of train_ppg_cnn_coin_v5.split_by_patient_segment_count —
the script version that produced SQI/results_final (that module imports
TensorFlow at top level, so it is not imported here).
`verify_against_reference()` checks the result against the saved predictions
of the proposed model, so any drift is caught immediately.

Unlike SQI/load_data.load_splits, this module returns UN-normalised arrays
(PPG as stored in PulseDB subsets, i.e. per-segment min-max in [0, 1], and raw
demographic values), because every replicated paper applies its own
pre-processing and scaling.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SQI_DIR = REPO_ROOT / "SQI"
SUBSETS_DIR = SQI_DIR / "subsets"
REFERENCE_DIR = SQI_DIR / "results_final"          # proposed CNN-COIN results
RELATED_DIR = REPO_ROOT / "related_works"

FS = 125.0                      # PulseDB sampling rate (Hz)
SEGMENT_LEN = 1250              # 10 s
SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

DEMO_NAMES = ["Age", "BMI", "Gender", "Height", "Weight"]   # column order in npz
TARGETS = {"sbp": 0, "dbp": 1}                              # column in labels

if str(SQI_DIR) not in sys.path:
    sys.path.insert(0, str(SQI_DIR))
from load_data import _aggregate, _discover, _filter_good, _patient_split  # noqa: E402


@dataclass
class Dataset:
    ppg: np.ndarray            # (N, 1250) float32, PulseDB PPG (per-segment min-max [0,1])
    labels: np.ndarray         # (N, 2)    float32, [SBP, DBP] mmHg
    subject_id: np.ndarray     # (N,)      int
    demo: pd.DataFrame         # (N, 5)    raw Age, BMI, Gender(1=M,0=F), Height(cm), Weight(kg)
    morph: np.ndarray          # (N, 7)    raw mPTP morphology features (same as CNN-COIN)
    split: np.ndarray          # (N,)      'train' | 'val' | 'test'
    fs: float = FS
    meta: dict = field(default_factory=dict)

    def idx(self, name: str) -> np.ndarray:
        return np.flatnonzero(self.split == name)

    def y(self, target: str) -> np.ndarray:
        return self.labels[:, TARGETS[target]].astype(np.float64)

    def __len__(self) -> int:
        return len(self.labels)


def _split_by_patient_segment_count(sid: np.ndarray, test_ratio: float, val_ratio: float,
                                    seed: int) -> np.ndarray:
    """Port of train_ppg_cnn_coin_v5.split_by_patient_segment_count (the version that
    produced SQI/results_final): test = the `test_ratio` fraction of patients with the
    MOST segments; remaining patients shuffled (seed) into val / train."""
    unique_ids, counts = np.unique(sid, return_counts=True)
    n_patients = len(unique_ids)
    order = np.argsort(-counts)                       # same (non-stable) sort as v5
    sorted_ids = unique_ids[order]
    n_test = max(1, round(n_patients * test_ratio))
    test_ids, remaining = sorted_ids[:n_test], sorted_ids[n_test:]
    rng = np.random.default_rng(seed)
    remaining = remaining[rng.permutation(len(remaining))]
    n_val = max(1, round(n_patients * val_ratio)) if val_ratio > 0 else 0
    n_val = min(n_val, max(0, len(remaining) - 1))

    split = np.full(len(sid), "train", dtype=object)
    split[np.isin(sid, remaining[:n_val])] = "val"
    split[np.isin(sid, test_ids)] = "test"
    return split.astype(str)


def load_dataset(verbose: bool = True) -> Dataset:
    data = _filter_good(_aggregate(_discover(SUBSETS_DIR)))
    # v5 first calls load_splits() (random 70/15/15 split, seed 42) and then
    # concatenates train → val → test before re-splitting.  Reproducing that row
    # order makes our test rows line up 1:1 with SQI/results_final/*/predictions_test.csv
    tr0, va0, te0 = _patient_split(data, TRAIN_RATIO, VAL_RATIO, seed=SEED)
    order = np.concatenate([np.flatnonzero(tr0), np.flatnonzero(va0), np.flatnonzero(te0)])
    data = {k: v[order] for k, v in data.items() if isinstance(v, np.ndarray) and len(v) == len(tr0)}

    sid = np.asarray(data["subject_id"])
    split = _split_by_patient_segment_count(sid, TEST_RATIO, VAL_RATIO, SEED)

    demo = pd.DataFrame(data["demo"].astype(np.float64), columns=DEMO_NAMES)
    # Gender is stored as an ASCII code ('M' = 77, 'F' = 70) → 1 = male, 0 = female
    demo["Gender"] = (demo["Gender"] == ord("M")).astype(np.float64)

    ds = Dataset(ppg=data["ppg"].astype(np.float64), labels=data["labels"].astype(np.float64),
                 subject_id=sid, demo=demo, morph=data["morph_features"].astype(np.float64),
                 split=split)
    if verbose:
        for s in ("train", "val", "test"):
            i = ds.idx(s)
            print(f"  {s:5s}: {len(i):6d} segments  {len(np.unique(sid[i])):5d} patients")
    return ds


def verify_against_reference(ds: Dataset) -> None:
    """Assert that the test split is identical (patients, segments, order, labels)
    to the one used by the proposed CNN-COIN model."""
    te = ds.idx("test")
    for target in ("sbp", "dbp"):
        ref = pd.read_csv(REFERENCE_DIR / f"{target}_morph_demo" / "predictions_test.csv")
        assert len(ref) == len(te), f"{target}: {len(ref)} ref segments vs {len(te)}"
        assert (ref["patient_id"].to_numpy() == ds.subject_id[te]).all(), "patient order differs"
        assert np.allclose(ref["true"].to_numpy(), ds.y(target)[te], atol=1e-3), "labels differ"
    ref_sum = pd.read_csv(REFERENCE_DIR / "sbp_morph_demo" / "patient_metrics_summary.csv")
    n_ref = dict(zip(ref_sum["split"], ref_sum["n"]))
    for s in ("train", "val", "test"):
        n = len(np.unique(ds.subject_id[ds.idx(s)]))
        assert n == n_ref[s], f"{s}: {n} patients vs reference {n_ref[s]}"
    print("  ✓ split identical to the CNN-COIN reference (SQI/results_final)")


if __name__ == "__main__":
    d = load_dataset()
    verify_against_reference(d)
