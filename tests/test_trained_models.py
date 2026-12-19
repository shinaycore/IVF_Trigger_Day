"""Checks on the real pipeline outputs; skipped until `dvc repro` or `dvc pull` has run."""

import json
from pathlib import Path

import pytest

from conftest import EARLY_VISIT, GROWING_SERIES, MATURE_VISIT
from ivf_trigger.inference import VisitInput, VisitSeries, load_models

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
METRICS = ROOT / "reports" / "metrics.json"

pytestmark = pytest.mark.skipif(
    not (MODELS_DIR / "tuned_decision_tree.pkl").exists(), reason="run `dvc pull` first"
)


def test_trained_models_agree_on_clear_cases():
    models = load_models(MODELS_DIR)
    for key in ("dt", "xgb"):
        assert models[key].predict(VisitInput(**MATURE_VISIT)).trigger_recommended
        assert not models[key].predict(VisitInput(**EARLY_VISIT)).trigger_recommended


def test_forecast_rises_as_follicles_approach_trigger_size():
    forecaster = load_models(MODELS_DIR)["forecast"]
    early = forecaster.predict_series(VisitSeries(visits=GROWING_SERIES[:1]))
    late = forecaster.predict_series(VisitSeries(visits=GROWING_SERIES))
    assert late.probability > early.probability


def test_served_models_beat_the_baseline_in_cross_validation():
    metrics = json.loads(METRICS.read_text())
    for task in ("current_visit", "next_visit"):
        served = [s for s in metrics["served"].values() if s["task"] == task]
        baseline = metrics[task]["visit"]["Baseline: follicle size only"]["cv_pr_auc"]
        assert all(s["cv_pr_auc"] > baseline for s in served)


def test_next_visit_forecast_is_far_above_chance():
    metrics = json.loads(METRICS.read_text())
    split = metrics["next_visit"]["split"]
    base_rate = split["train_positives"] / split["train_rows"]
    assert metrics["served"]["forecast"]["cv_pr_auc"] > 4 * base_rate
