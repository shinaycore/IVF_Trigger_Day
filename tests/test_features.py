import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_series
from ivf_trigger.features import (
    ID_COL,
    NEXT_TARGET_COL,
    TARGET_COL,
    TREND_COLUMNS,
    add_next_visit_target,
    add_trend_features,
)


def test_trend_features_never_use_future_visits():
    """Dropping later visits must not change any earlier visit's features."""
    visits = synthetic_series()
    full = add_trend_features(visits).set_index([ID_COL, "Day"])
    for cutoff in range(6, 12):
        truncated = add_trend_features(visits[visits.Day <= cutoff]).set_index([ID_COL, "Day"])
        pd.testing.assert_frame_equal(
            truncated[TREND_COLUMNS], full.loc[truncated.index, TREND_COLUMNS]
        )


def test_trend_features_values():
    visits = pd.DataFrame(
        {
            ID_COL: ["A", "A", "A"],
            "Day": [6, 8, 9],
            "Avg_Follicle_Size_mm": [10.0, 13.0, 14.5],
            "Follicle_Count": [8, 10, 9],
            "Estradiol_pg_mL": [100.0, 400.0, 800.0],
        }
    )
    out = add_trend_features(visits)
    assert out.visit_number.tolist() == [1, 2, 3]
    assert np.isnan(out.mean_size_growth_mm_per_day.iloc[0])
    assert out.mean_size_growth_mm_per_day.iloc[1:].tolist() == [1.5, 1.5]
    assert out.projected_next_size_mm.iloc[2] == 16.0
    assert out.mean_e2_log_growth_per_day.iloc[2] == pytest.approx(np.log(8) / 3)
    assert out.max_follicle_count_so_far.tolist() == [8, 10, 10]


def test_trend_features_are_per_patient():
    visits = pd.DataFrame(
        {
            ID_COL: ["A", "B"],
            "Day": [6, 7],
            "Avg_Follicle_Size_mm": [10.0, 20.0],
            "Follicle_Count": [5, 9],
            "Estradiol_pg_mL": [100.0, 2000.0],
        }
    )
    out = add_trend_features(visits)
    assert out.visit_number.tolist() == [1, 1]
    assert out.mean_size_growth_mm_per_day.isna().all()


def test_next_visit_target_marks_the_visit_before_trigger():
    visits = pd.DataFrame(
        {
            ID_COL: ["A", "A", "A", "B", "B"],
            "Day": [6, 7, 8, 6, 7],
            TARGET_COL: [0, 0, 1, 0, 0],
        }
    )
    out = add_next_visit_target(visits)
    # Each patient's last visit has no next visit and is dropped.
    assert list(zip(out[ID_COL], out.Day, out[NEXT_TARGET_COL], strict=True)) == [
        ("A", 6, 0),
        ("A", 7, 1),
        ("B", 6, 0),
    ]
