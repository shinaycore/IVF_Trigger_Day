"""Column names and feature engineering shared by preprocessing, training and serving."""

import numpy as np
import pandas as pd

ID_COL = "Patient_ID"
DAY_COL = "Day"
TARGET_COL = "Trigger_Recommended (0/1)"
NEXT_TARGET_COL = "Trigger_At_Next_Visit"

FEATURE_COLUMNS = [
    "Age",
    "AMH (ng/mL)",
    "Day",
    "Avg_Follicle_Size_mm",
    "Follicle_Count",
    "Estradiol_pg_mL",
    "Progesterone_ng_mL",
]

# Baseline values that do not change during one stimulation cycle.
PER_PATIENT_CONSTANT_COLUMNS = ["Age", "AMH (ng/mL)"]

# Trend features built from a patient's visits up to and including the current one.
TREND_COLUMNS = [
    "visit_number",
    "mean_size_growth_mm_per_day",
    "projected_next_size_mm",
    "mean_e2_log_growth_per_day",
    "max_follicle_count_so_far",
]

KNOWN_COLUMNS = FEATURE_COLUMNS + TREND_COLUMNS


def add_trend_features(visits: pd.DataFrame) -> pd.DataFrame:
    """Add TREND_COLUMNS using only each visit's own and earlier visits.

    Growth rates are averaged from the patient's first visit rather than taken
    day over day, because single-day differences in follicle size are noisy.
    On a patient's first visit there is no history, so the rates are NaN;
    the models handle missing values (XGBoost natively, others via imputation).
    """
    df = visits.sort_values([ID_COL, DAY_COL]).copy()
    by_patient = df.groupby(ID_COL)
    elapsed = (df[DAY_COL] - by_patient[DAY_COL].transform("first")).replace(0, np.nan)
    log_e2 = np.log(df["Estradiol_pg_mL"].clip(lower=1))

    df["visit_number"] = by_patient.cumcount() + 1
    df["mean_size_growth_mm_per_day"] = (
        df["Avg_Follicle_Size_mm"] - by_patient["Avg_Follicle_Size_mm"].transform("first")
    ) / elapsed
    df["projected_next_size_mm"] = df["Avg_Follicle_Size_mm"] + df["mean_size_growth_mm_per_day"]
    df["mean_e2_log_growth_per_day"] = (
        log_e2 - log_e2.groupby(df[ID_COL]).transform("first")
    ) / elapsed
    df["max_follicle_count_so_far"] = by_patient["Follicle_Count"].cummax()
    return df


def add_next_visit_target(visits: pd.DataFrame) -> pd.DataFrame:
    """Label each visit with whether the patient's following visit is the trigger day.

    A patient's last visit has no following visit, so it is dropped: its
    next-visit outcome is unknown.
    """
    df = visits.sort_values([ID_COL, DAY_COL]).copy()
    df[NEXT_TARGET_COL] = df.groupby(ID_COL)[TARGET_COL].shift(-1)
    df = df[df[NEXT_TARGET_COL].notna()].copy()
    df[NEXT_TARGET_COL] = df[NEXT_TARGET_COL].astype(int)
    return df
