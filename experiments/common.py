"""
Shared pieces for the CNN-COIN improvement experiments.

Data, split and metrics come from related_works.common, which reproduces the
CNN-COIN protocol exactly (split verified segment by segment against
SQI/results_final). Every experiment is therefore scored on the same 375 test
patients as the article.

Feature tables
--------------
  morph        7 mPTP morphology features (the CNN-COIN input)
  demo         Age, BMI, Gender, Height, Weight
  chowdhury    107 features of ref [22] (cache from related_works)
  nishan       46 best-cycle features of ref [21]
  ibi          12 inter-beat-interval features of ref [24]
Demographic columns, and any feature built from them (e.g. Height/dT), are
tagged so "no demographics" variants can drop them all.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from related_works.common.data import load_dataset, verify_against_reference  # noqa: E402

EXP_DIR = Path(__file__).resolve().parent
RESULTS = EXP_DIR / "results"
RW = ROOT / "related_works"
DEMO_COLS = ["Age", "BMI", "Gender", "Height", "Weight"]
MORPH_COLS = ["cardiac_period_s", "diastolic_time_s", "diastolic_width_25_s", "diastolic_width_75_s",
              "sum_width_33_s", "sum_width_75_s", "ratio_width_10"]
DEMO_TOKENS = ("Age", "BMI", "Gender", "Height", "Weight")


def get_dataset(verbose=False):
    ds = load_dataset(verbose=verbose)
    verify_against_reference(ds)
    return ds


def is_demographic(name: str) -> bool:
    return any(t in name for t in DEMO_TOKENS)


def feature_table(ds) -> pd.DataFrame:
    """All tabular features, one row per segment (dataset order), prefixed by source."""
    parts = [pd.DataFrame(ds.morph, columns=[f"morph:{c}" for c in MORPH_COLS]),
             ds.demo[DEMO_COLS].reset_index(drop=True).add_prefix("demo:")]
    ch = pd.read_csv(RW / "ref22_chowdhury2020_gpr/cache/features.csv.gz").drop(columns=["n_valid_cycles"])
    ch = ch.drop(columns=[c for c in DEMO_COLS if c in ch])            # raw demo already present
    parts.append(ch.add_prefix("chowdhury:"))
    ni = pd.read_csv(RW / "ref21_nishan2024_svr/cache/features.csv.gz").drop(
        columns=["fallback_cycle", "Gender", "Age"])
    parts.append(ni.add_prefix("nishan:"))
    ibi = pd.read_csv(RW / "ref24_samimi2023_ann/cache/ibi_features.csv.gz")
    parts.append(ibi.add_prefix("ibi:"))
    df = pd.concat(parts, axis=1)
    assert len(df) == len(ds)
    return df.replace([np.inf, -np.inf], np.nan)


def columns(df: pd.DataFrame, sources: list[str], demographics: bool) -> list[str]:
    cols = [c for c in df.columns if c.split(":")[0] in sources]
    if not demographics:
        cols = [c for c in cols if not is_demographic(c.split(":", 1)[1])]
    elif "demo" not in sources:
        cols += [f"demo:{c}" for c in DEMO_COLS]
    return cols


def row_from_dir(d: Path, extra: dict) -> dict:
    v = pd.read_csv(d / "patient_metrics_val.csv").iloc[0]
    t = pd.read_csv(d / "patient_metrics_test.csv").iloc[0]
    return {**extra, **{f"val_{k}": v[k] for k in ("MAE", "RMSE", "STD", "ME", "R2")},
            **{f"test_{k}": t[k] for k in ("MAE", "RMSE", "STD", "ME", "R2")}}
