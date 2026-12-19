"""Model artifacts, input validation and prediction, shared by training and serving."""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .features import DAY_COL, FEATURE_COLUMNS, ID_COL, KNOWN_COLUMNS, add_trend_features

logger = logging.getLogger(__name__)

ARTIFACT_FORMAT_VERSION = 3

CURRENT_VISIT = "current_visit"
NEXT_VISIT = "next_visit"

# Artifact file for each model the service exposes: key -> filename.
SERVED_MODELS = {
    "dt": "tuned_decision_tree.pkl",
    "xgb": "tuned_xgboost.pkl",
    "forecast": "next_visit_forecast.pkl",
}
DEFAULT_MODEL = "dt"
FORECAST_MODEL = "forecast"

LABELS = {
    CURRENT_VISIT: ("Trigger Recommended", "No Trigger"),
    NEXT_VISIT: ("Trigger likely at next visit", "Trigger unlikely at next visit"),
}


class VisitInput(BaseModel):
    """One monitoring visit. Ranges are generous bounds on physiologically
    possible values, wider than the training data, to reject typos and unit
    mistakes rather than unusual patients."""

    model_config = ConfigDict(extra="forbid")

    age: float = Field(ge=18, le=55, description="Age in years")
    amh: float = Field(ge=0, le=25, description="Anti-Mullerian hormone, ng/mL")
    day: int = Field(ge=1, le=30, description="Stimulation day")
    follicle_size: float = Field(ge=0, le=40, description="Average follicle size, mm")
    follicle_count: int = Field(ge=0, le=60, description="Number of follicles")
    estradiol: float = Field(ge=0, le=10_000, description="Estradiol, pg/mL")
    progesterone: float = Field(ge=0, le=10, description="Progesterone, ng/mL")

    def to_row(self) -> dict[str, float]:
        return {
            "Age": self.age,
            "AMH (ng/mL)": self.amh,
            "Day": self.day,
            "Avg_Follicle_Size_mm": self.follicle_size,
            "Follicle_Count": self.follicle_count,
            "Estradiol_pg_mL": self.estradiol,
            "Progesterone_ng_mL": self.progesterone,
        }

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([self.to_row()])[FEATURE_COLUMNS]


class VisitSeries(BaseModel):
    """One patient's visits in this cycle so far, oldest first; the last is the current visit."""

    model_config = ConfigDict(extra="forbid")

    visits: list[VisitInput] = Field(min_length=1, max_length=30)

    @field_validator("visits")
    @classmethod
    def days_strictly_increase(cls, visits: list[VisitInput]) -> list[VisitInput]:
        days = [v.day for v in visits]
        if any(later <= earlier for earlier, later in itertools.pairwise(days)):
            raise ValueError("visit days must be strictly increasing, oldest first")
        return visits

    def current_with_trend(self) -> pd.DataFrame:
        """The current visit's row, with trend features computed from the whole series."""
        frame = pd.DataFrame([{ID_COL: "request", **v.to_row()} for v in self.visits])
        return add_trend_features(frame).sort_values(DAY_COL).tail(1)


@dataclass(frozen=True)
class Prediction:
    task: str
    positive: bool
    probability: float
    threshold: float
    model_key: str
    model_name: str

    @property
    def trigger_recommended(self) -> bool:
        return self.positive

    def to_dict(self) -> dict[str, Any]:
        positive_label, negative_label = LABELS[self.task]
        result = {
            "task": self.task,
            "label": positive_label if self.positive else negative_label,
            "probability": round(self.probability, 4),
            "threshold": round(self.threshold, 4),
            "model": {"key": self.model_key, "name": self.model_name},
        }
        key = "trigger_recommended" if self.task == CURRENT_VISIT else "trigger_likely_next_visit"
        return {key: self.positive, **result}


@dataclass(frozen=True)
class ModelArtifact:
    key: str
    name: str
    task: str
    model: Any
    feature_columns: list[str]
    threshold: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def needs_history(self) -> bool:
        return set(self.feature_columns) != set(FEATURE_COLUMNS)

    def predict_frame(self, frame: pd.DataFrame) -> Prediction:
        probability = float(self.model.predict_proba(frame[self.feature_columns])[0, 1])
        return Prediction(
            task=self.task,
            positive=probability >= self.threshold,
            probability=probability,
            threshold=self.threshold,
            model_key=self.key,
            model_name=self.name,
        )

    def predict(self, visit: VisitInput) -> Prediction:
        if self.needs_history:
            raise ValueError(f"{self.name} needs the visit history; use predict_series.")
        return self.predict_frame(visit.to_frame())

    def predict_series(self, series: VisitSeries) -> Prediction:
        return self.predict_frame(series.current_with_trend())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "format_version": ARTIFACT_FORMAT_VERSION,
                "model": self.model,
                "model_name": self.name,
                "task": self.task,
                "feature_columns": self.feature_columns,
                "threshold": self.threshold,
                "metadata": self.metadata,
            },
            path,
        )

    @classmethod
    def load(cls, key: str, path: Path) -> ModelArtifact:
        # joblib uses pickle: only load artifacts produced by this project's pipeline.
        raw = joblib.load(path)
        if raw.get("format_version") != ARTIFACT_FORMAT_VERSION:
            raise ValueError(
                f"{path} has artifact format {raw.get('format_version')!r}, expected "
                f"{ARTIFACT_FORMAT_VERSION}; rebuild it with `dvc repro`."
            )
        unknown = set(raw["feature_columns"]) - set(KNOWN_COLUMNS)
        if unknown:
            raise ValueError(f"{path} uses features this service cannot build: {unknown}")
        trained_with = raw["metadata"].get("sklearn_version")
        if trained_with and trained_with != sklearn.__version__:
            logger.warning(
                "%s was trained with scikit-learn %s but %s is installed",
                path.name,
                trained_with,
                sklearn.__version__,
            )
        return cls(
            key=key,
            name=raw["model_name"],
            task=raw["task"],
            model=raw["model"],
            feature_columns=raw["feature_columns"],
            threshold=float(raw["threshold"]),
            metadata=raw["metadata"],
        )


def load_models(models_dir: Path) -> dict[str, ModelArtifact]:
    """Load every served model, failing fast with a clear message if one is missing."""
    missing = [name for name in SERVED_MODELS.values() if not (models_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Model files {missing} not found in {models_dir}. Run `dvc pull` or `dvc repro`."
        )
    models = {
        key: ModelArtifact.load(key, models_dir / name) for key, name in SERVED_MODELS.items()
    }
    if models[FORECAST_MODEL].task != NEXT_VISIT:
        raise ValueError(f"{SERVED_MODELS[FORECAST_MODEL]} is not a next-visit model.")
    for artifact in models.values():
        logger.info(
            "Loaded %s for %s (threshold %.3f)", artifact.name, artifact.task, artifact.threshold
        )
    return models
