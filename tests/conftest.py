import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from ivf_trigger.features import (
    FEATURE_COLUMNS,
    ID_COL,
    NEXT_TARGET_COL,
    TARGET_COL,
    TREND_COLUMNS,
    add_next_visit_target,
    add_trend_features,
)
from ivf_trigger.inference import (
    CURRENT_VISIT,
    FORECAST_MODEL,
    NEXT_VISIT,
    SERVED_MODELS,
    ModelArtifact,
)


def synthetic_visits(n: int = 400, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Visits labelled by the rule the real data follows: big follicles, enough of them."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "Age": rng.integers(22, 45, n),
            "AMH (ng/mL)": rng.uniform(0.8, 6.5, n),
            "Day": rng.integers(6, 13, n),
            "Avg_Follicle_Size_mm": rng.uniform(8, 21, n),
            "Follicle_Count": rng.integers(1, 18, n),
            "Estradiol_pg_mL": rng.uniform(50, 3000, n),
            "Progesterone_ng_mL": rng.uniform(0.1, 1.0, n),
        }
    )[FEATURE_COLUMNS]
    y = ((X["Avg_Follicle_Size_mm"] > 17) & (X["Follicle_Count"] >= 8)).astype(int).to_numpy()
    return X, y


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory):
    X, y = synthetic_visits()
    directory = tmp_path_factory.mktemp("models")
    estimators = {
        "dt": ("Test Decision Tree", DecisionTreeClassifier(max_depth=3, random_state=0)),
        "xgb": ("Test XGBoost", XGBClassifier(n_estimators=30, max_depth=2, random_state=0)),
    }
    for key, (name, estimator) in estimators.items():
        ModelArtifact(
            key=key,
            name=name,
            task=CURRENT_VISIT,
            model=estimator.fit(X, y),
            feature_columns=FEATURE_COLUMNS,
            threshold=0.5,
            metadata={"trained_at": "test"},
        ).save(directory / SERVED_MODELS[key])

    # Forecast model on visit + trend features, so serving must build the trend.
    visits = add_trend_features(synthetic_series())
    rows = add_next_visit_target(visits)
    features = FEATURE_COLUMNS + TREND_COLUMNS
    forecaster = make_pipeline(SimpleImputer(), LogisticRegression(max_iter=2000))
    ModelArtifact(
        key=FORECAST_MODEL,
        name="Test Forecast",
        task=NEXT_VISIT,
        model=forecaster.fit(rows[features], rows[NEXT_TARGET_COL]),
        feature_columns=features,
        threshold=0.3,
        metadata={"trained_at": "test"},
    ).save(directory / SERVED_MODELS[FORECAST_MODEL])
    return directory


def synthetic_series(patients: int = 60, seed: int = 1) -> pd.DataFrame:
    """Daily visits per patient with growing follicles; trigger on the first day >17 mm."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(patients):
        size, growth = rng.uniform(8, 11), rng.uniform(0.8, 2.0)
        for day in range(6, 13):
            triggered = size > 17
            rows.append(
                {
                    ID_COL: f"P{p:03d}",
                    "Age": 33,
                    "AMH (ng/mL)": 2.5,
                    "Day": day,
                    "Avg_Follicle_Size_mm": round(size, 1),
                    "Follicle_Count": 9,
                    "Estradiol_pg_mL": 100 * size,
                    "Progesterone_ng_mL": 0.5,
                    TARGET_COL: int(triggered),
                }
            )
            if triggered:
                break
            size += growth + rng.normal(0, 0.3)
    return pd.DataFrame(rows)


@pytest.fixture
def client(models_dir):
    from ivf_trigger.app import create_app

    app = create_app(models_dir)
    app.config.update(TESTING=True)
    return app.test_client()


MATURE_VISIT = {
    "age": 33,
    "amh": 2.5,
    "day": 11,
    "follicle_size": 18.5,
    "follicle_count": 10,
    "estradiol": 1800,
    "progesterone": 0.6,
}
EARLY_VISIT = {**MATURE_VISIT, "day": 7, "follicle_size": 11.0, "estradiol": 300}

# Three visits of a patient whose follicles are approaching trigger size.
GROWING_SERIES = [
    {**MATURE_VISIT, "day": 8, "follicle_size": 12.0, "estradiol": 600},
    {**MATURE_VISIT, "day": 9, "follicle_size": 14.0, "estradiol": 900},
    {**MATURE_VISIT, "day": 10, "follicle_size": 16.0, "estradiol": 1300},
]
