import joblib
import pytest
from pydantic import ValidationError

from conftest import EARLY_VISIT, GROWING_SERIES, MATURE_VISIT
from ivf_trigger.inference import (
    FORECAST_MODEL,
    SERVED_MODELS,
    ModelArtifact,
    VisitInput,
    VisitSeries,
    load_models,
)


def test_models_predict_with_saved_threshold(models_dir):
    for key in ("dt", "xgb"):
        artifact = load_models(models_dir)[key]
        assert artifact.predict(VisitInput(**MATURE_VISIT)).trigger_recommended
        assert not artifact.predict(VisitInput(**EARLY_VISIT)).trigger_recommended


@pytest.mark.parametrize(
    "field,value", [("age", 12), ("follicle_size", -1), ("estradiol", 22150), ("day", 45)]
)
def test_out_of_range_inputs_are_rejected(field, value):
    with pytest.raises(ValidationError):
        VisitInput(**{**MATURE_VISIT, field: value})


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        VisitInput(**MATURE_VISIT, patient_name="x")


def test_series_must_be_in_day_order():
    with pytest.raises(ValidationError, match="strictly increasing"):
        VisitSeries(visits=list(reversed(GROWING_SERIES)))


def test_series_builds_trend_for_the_current_visit():
    row = VisitSeries(visits=GROWING_SERIES).current_with_trend().iloc[0]
    assert row.Day == 10
    assert row.visit_number == 3
    assert row.mean_size_growth_mm_per_day == 2.0
    assert row.projected_next_size_mm == 18.0


def test_forecast_needs_history_and_scores_a_series(models_dir):
    forecaster = load_models(models_dir)[FORECAST_MODEL]
    with pytest.raises(ValueError, match="visit history"):
        forecaster.predict(VisitInput(**EARLY_VISIT))
    prediction = forecaster.predict_series(VisitSeries(visits=GROWING_SERIES))
    assert prediction.task == "next_visit"
    assert 0 <= prediction.probability <= 1


def test_missing_model_file_fails_with_clear_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="dvc pull"):
        load_models(tmp_path)


def test_old_artifact_format_is_rejected(tmp_path):
    path = tmp_path / "old.pkl"
    joblib.dump({"model": None, "model_name": "old", "feature_columns": []}, path)
    with pytest.raises(ValueError, match="artifact format"):
        ModelArtifact.load("dt", path)


def test_artifact_round_trip(models_dir):
    artifact = ModelArtifact.load("dt", models_dir / SERVED_MODELS["dt"])
    assert artifact.threshold == 0.5
    assert artifact.task == "current_visit"
    assert artifact.metadata["trained_at"] == "test"
