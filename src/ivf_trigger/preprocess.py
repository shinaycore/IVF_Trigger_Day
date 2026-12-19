"""Clean the raw trigger-day dataset.

Every rule works within one patient's own visits, so no information moves
between patients (and so none leaks between the train and test splits made
later by patient).

Steps, in order:
  1. Normalise patient IDs (strip, upper-case) so one patient is one ID.
  2. Drop exact duplicate rows, then any remaining duplicate (patient, day).
  3. Fill per-patient constants (AMH, Age) from the patient's other visits.
  4. Replace measurement spikes by interpolating between the patient's
     neighbouring visits. A spike is a value at least `ratio` times AND at
     least `min_jump` above the larger of its neighbours; the ratio alone
     would flag ordinary rows next to a floor value (estradiol 50 pg/mL is
     the assay floor, follicle count 1 is common).
  5. Drop positive labels that are clinically implausible (trigger
     recommended while the average follicle is still small).

Writes the cleaned CSV and a JSON report of every change.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .features import (
    DAY_COL,
    FEATURE_COLUMNS,
    ID_COL,
    PER_PATIENT_CONSTANT_COLUMNS,
    TARGET_COL,
)

logger = logging.getLogger(__name__)


def normalise_ids(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    df = df.copy()
    original = df[ID_COL].astype(str)
    df[ID_COL] = original.str.strip().str.upper()
    report["ids_normalised"] = int((original != df[ID_COL]).sum())
    return df


def drop_duplicates(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    report["exact_duplicates_dropped"] = before - len(df)

    before = len(df)
    df = df.drop_duplicates(subset=[ID_COL, DAY_COL], keep="first")
    report["conflicting_patient_day_rows_dropped"] = before - len(df)
    return df.sort_values([ID_COL, DAY_COL]).reset_index(drop=True)


def fill_patient_constants(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    df = df.copy()
    fills = {}
    for col in PER_PATIENT_CONSTANT_COLUMNS:
        missing_before = int(df[col].isna().sum())
        inconsistent = df.groupby(ID_COL)[col].nunique(dropna=True)
        df[col] = df.groupby(ID_COL)[col].transform(
            lambda s: s.fillna(s.dropna().iloc[0]) if s.notna().any() else s
        )
        # Patients with no value at all fall back to the dataset median.
        still_missing = int(df[col].isna().sum())
        if still_missing:
            df[col] = df[col].fillna(df[col].median())
        fills[col] = {
            "missing": missing_before,
            "filled_from_same_patient": missing_before - still_missing,
            "filled_from_global_median": still_missing,
            "patients_with_conflicting_values": int((inconsistent > 1).sum()),
        }
    report["constant_fills"] = fills
    return df


def _neighbour_max(values: pd.Series) -> pd.Series:
    """Largest of the previous and next visit's value (ignoring missing)."""
    return pd.concat([values.shift(1), values.shift(-1)], axis=1).max(axis=1)


def fix_spikes(df: pd.DataFrame, spike_rules: dict, report: dict) -> pd.DataFrame:
    df = df.sort_values([ID_COL, DAY_COL]).copy()
    fixes = []
    for col, rule in spike_rules.items():
        neighbour = df.groupby(ID_COL)[col].transform(_neighbour_max)
        is_spike = (
            neighbour.notna()
            & (df[col] >= rule["ratio"] * neighbour)
            & (df[col] - neighbour >= rule["min_jump"])
        )
        for idx in df.index[is_spike]:
            fixes.append(
                {
                    "patient": df.at[idx, ID_COL],
                    "day": int(df.at[idx, DAY_COL]),
                    "column": col,
                    "original": float(df.at[idx, col]),
                    "largest_neighbour": float(neighbour.at[idx]),
                }
            )
        df.loc[is_spike, col] = np.nan
        df[col] = df.groupby(ID_COL)[col].transform(lambda s: s.interpolate(limit_direction="both"))
        if col == "Follicle_Count":
            df[col] = np.floor(df[col] + 0.5)  # round half up
    for fix in fixes:
        row = df[(df[ID_COL] == fix["patient"]) & (df[DAY_COL] == fix["day"])]
        fix["replacement"] = float(row[fix["column"]].iloc[0])
    report["spikes_replaced"] = fixes
    return df.reset_index(drop=True)


def drop_implausible_positives(
    df: pd.DataFrame, min_follicle_mm: float, report: dict
) -> pd.DataFrame:
    suspect = (df[TARGET_COL] == 1) & (df["Avg_Follicle_Size_mm"] < min_follicle_mm)
    report["implausible_positives_dropped"] = [
        {
            "patient": r[ID_COL],
            "day": int(r[DAY_COL]),
            "avg_follicle_size_mm": float(r["Avg_Follicle_Size_mm"]),
        }
        for _, r in df[suspect].iterrows()
    ]
    return df[~suspect].reset_index(drop=True)


def clean(raw: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, dict]:
    report: dict = {"raw_rows": len(raw), "raw_patient_ids": int(raw[ID_COL].nunique())}
    df = normalise_ids(raw, report)
    df = drop_duplicates(df, report)
    df = fill_patient_constants(df, report)
    df = fix_spikes(df, params["spike_rules"], report)
    df = drop_implausible_positives(df, params["min_trigger_follicle_mm"], report)

    remaining_missing = df[FEATURE_COLUMNS].isna().sum()
    if remaining_missing.any():
        raise ValueError(f"Missing values remain after cleaning:\n{remaining_missing}")

    df[TARGET_COL] = df[TARGET_COL].astype(int)
    report["clean_rows"] = len(df)
    report["clean_patients"] = int(df[ID_COL].nunique())
    report["positive_rows"] = int(df[TARGET_COL].sum())
    report["positive_patients"] = int(df.groupby(ID_COL)[TARGET_COL].max().sum())
    return df[[ID_COL, *FEATURE_COLUMNS, TARGET_COL]], report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    params = yaml.safe_load(args.params.read_text())["preprocess"]
    raw = pd.read_csv(params["dataset_path"])
    df, report = clean(raw, params)

    out = Path(params["output_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, lineterminator="\n")  # same bytes on every OS

    report_path = Path(params["report_path"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    logger.info(
        "Cleaned %d -> %d rows (%d patients): %d spikes fixed, %d labels dropped",
        report["raw_rows"],
        report["clean_rows"],
        report["clean_patients"],
        len(report["spikes_replaced"]),
        len(report["implausible_positives_dropped"]),
    )


if __name__ == "__main__":
    main()
