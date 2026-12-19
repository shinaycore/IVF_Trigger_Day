import numpy as np
import pandas as pd
import pytest

from ivf_trigger.features import ID_COL, TARGET_COL
from ivf_trigger.preprocess import clean

PARAMS = {
    "spike_rules": {
        "Follicle_Count": {"ratio": 4, "min_jump": 30},
        "Estradiol_pg_mL": {"ratio": 5, "min_jump": 5000},
    },
    "min_trigger_follicle_mm": 14,
}


def visit(pid, day, size=12.0, count=8, e2=500.0, amh=2.0, label=0):
    return {
        ID_COL: pid,
        "Age": 33,
        "AMH (ng/mL)": amh,
        "Day": day,
        "Avg_Follicle_Size_mm": size,
        "Follicle_Count": count,
        "Estradiol_pg_mL": e2,
        "Progesterone_ng_mL": 0.4,
        TARGET_COL: label,
    }


def run(*rows):
    return clean(pd.DataFrame(list(rows)), PARAMS)


def test_ids_are_normalised_so_one_patient_is_one_id():
    df, report = run(visit("P0001", 6), visit(" p0001", 7))
    assert df[ID_COL].unique().tolist() == ["P0001"]
    assert report["ids_normalised"] == 1


def test_exact_duplicates_are_dropped():
    df, report = run(visit("P0001", 6), visit("P0001", 6), visit("P0001", 7))
    assert len(df) == 2
    assert report["exact_duplicates_dropped"] == 1


def test_missing_amh_is_filled_from_same_patient_not_global_median():
    df, _ = run(
        visit("P0001", 6, amh=5.0),
        visit("P0001", 7, amh=np.nan),
        visit("P0002", 6, amh=1.0),
        visit("P0002", 7, amh=1.0),
    )
    assert df.loc[(df[ID_COL] == "P0001") & (df.Day == 7), "AMH (ng/mL)"].item() == 5.0


def test_patient_with_no_amh_falls_back_to_global_median():
    df, report = run(visit("P0001", 6, amh=np.nan), visit("P0002", 6, amh=3.0))
    assert df.loc[df[ID_COL] == "P0001", "AMH (ng/mL)"].item() == 3.0
    assert report["constant_fills"]["AMH (ng/mL)"]["filled_from_global_median"] == 1


def test_spikes_are_interpolated_within_patient():
    df, report = run(
        visit("P0001", 6, count=10, e2=1000),
        visit("P0001", 7, count=55, e2=15000),
        visit("P0001", 8, count=12, e2=2000),
    )
    day7 = df[df.Day == 7].iloc[0]
    assert day7.Follicle_Count == 11
    assert day7.Estradiol_pg_mL == 1500
    assert len(report["spikes_replaced"]) == 2


def test_spike_on_last_visit_takes_previous_value():
    df, _ = run(visit("P0001", 9, e2=1149), visit("P0001", 10, e2=14220))
    assert df.Estradiol_pg_mL.tolist() == [1149, 1149]


def test_rise_from_assay_floor_is_not_a_spike():
    # 50 -> 517 is a 10x ratio but a normal estradiol rise.
    df, report = run(visit("P0001", 6, e2=50), visit("P0001", 7, e2=517))
    assert report["spikes_replaced"] == []
    assert df.Estradiol_pg_mL.tolist() == [50, 517]


def test_implausible_positive_labels_are_dropped():
    df, report = run(visit("P0001", 6, size=9.3, label=1), visit("P0001", 11, size=18.5, label=1))
    assert df.Day.tolist() == [11]
    assert len(report["implausible_positives_dropped"]) == 1


def test_cleaning_does_not_mix_patients():
    # P0002's large values must not affect P0001's interpolation.
    df, _ = run(
        visit("P0001", 6, e2=100),
        visit("P0001", 7, e2=200),
        visit("P0002", 6, e2=20000),
        visit("P0002", 7, e2=2500),
    )
    assert df.loc[df[ID_COL] == "P0001", "Estradiol_pg_mL"].tolist() == [100, 200]


@pytest.mark.parametrize("column", ["Day", "Avg_Follicle_Size_mm", "Progesterone_ng_mL"])
def test_unrecoverable_missing_values_raise(column):
    row = visit("P0001", 6)
    row[column] = np.nan
    with pytest.raises(ValueError, match="Missing values remain"):
        run(row)
