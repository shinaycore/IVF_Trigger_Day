"""Train and evaluate trigger-day models with patient-level splits.

Two tasks, both scored per monitoring visit:

  current_visit  Is a trigger recommended at this visit? (served: dt, xgb)
  next_visit     Will the patient's next visit be the trigger day? Trained on
                 visit-only features and on visit + trend features, as an
                 ablation; the better model by cross-validation is served.

Each patient has several daily visits, so every split is by patient: one
patient-level holdout is drawn once and shared by every task, and all
cross-validation uses StratifiedGroupKFold.

For every candidate model:
  1. Grid-search hyperparameters on the training patients, scored by average
     precision (PR AUC), which suits a rare positive class.
  2. Repeat grouped cross-validation with several shuffles and report the mean
     and spread of PR AUC, so small differences are not over-read.
  3. Pick a decision threshold from out-of-fold predictions by maximising
     F-beta (beta > 1 favours recall).
  4. Score once on the held-out patients at that threshold.

A one-feature baseline (average follicle size) goes through the same steps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
import yaml
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .features import (
    FEATURE_COLUMNS,
    ID_COL,
    NEXT_TARGET_COL,
    TARGET_COL,
    TREND_COLUMNS,
    add_next_visit_target,
    add_trend_features,
)
from .inference import SERVED_MODELS, ModelArtifact

logger = logging.getLogger(__name__)

# Serve the candidate with the highest mean CV PR AUC across every experiment
# marked BEST for the same key. Ties go to the smaller feature set: a feature
# set only earns its place if it measurably helps.
BEST = "best"


@dataclass(frozen=True)
class Experiment:
    task: str
    feature_set: str
    target: str
    features: list[str]
    # Candidate name (or BEST) -> served model key in inference.SERVED_MODELS.
    serve: dict[str, str]


EXPERIMENTS = [
    Experiment(
        "current_visit",
        "visit",
        TARGET_COL,
        FEATURE_COLUMNS,
        serve={"Decision Tree": "dt", "XGBoost": "xgb"},
    ),
    Experiment("next_visit", "visit", NEXT_TARGET_COL, FEATURE_COLUMNS, serve={BEST: "forecast"}),
    Experiment(
        "next_visit",
        "visit+trend",
        NEXT_TARGET_COL,
        FEATURE_COLUMNS + TREND_COLUMNS,
        serve={BEST: "forecast"},
    ),
]


def candidates(random_state: int, scale_pos_weight: float) -> dict:
    return {
        "Logistic Regression": (
            make_pipeline(
                # Trend features are missing on a patient's first visit.
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(class_weight="balanced", max_iter=2000),
            ),
            {"logisticregression__C": [0.01, 0.1, 1, 10]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=random_state),
            {
                "max_depth": [2, 3, 4, 5],
                "min_samples_leaf": [1, 5, 10],
                "criterion": ["gini", "entropy"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=300, class_weight="balanced", random_state=random_state, n_jobs=1
            ),
            {"max_depth": [3, 5, None], "min_samples_leaf": [1, 4], "max_features": ["sqrt", None]},
        ),
        "XGBoost": (
            XGBClassifier(
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=1,
            ),
            {
                "n_estimators": [100, 300],
                "max_depth": [2, 3],
                "learning_rate": [0.03, 0.1],
                "subsample": [0.8, 1.0],
            },
        ),
    }


def patient_holdout(y, groups, test_size: float, random_state: int):
    n_splits = max(2, round(1 / test_size))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return next(splitter.split(np.zeros(len(y)), y, groups))


def best_threshold(y_true, scores, beta: float) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    # The last precision/recall pair has no threshold.
    p, r = precision[:-1], recall[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f = (1 + beta**2) * p * r / (beta**2 * p + r)
    return float(thresholds[int(np.argmax(np.nan_to_num(f)))])


def score(y_true, scores, threshold: float, beta: float, prefix: str) -> dict:
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        f"{prefix}_pr_auc": float(average_precision_score(y_true, scores)),
        f"{prefix}_roc_auc": float(roc_auc_score(y_true, scores)),
        f"{prefix}_precision": float(precision_score(y_true, pred, zero_division=0)),
        f"{prefix}_recall": float(recall_score(y_true, pred, zero_division=0)),
        f"{prefix}_f{beta:g}": float(fbeta_score(y_true, pred, beta=beta, zero_division=0)),
        f"{prefix}_tp": int(tp),
        f"{prefix}_fp": int(fp),
        f"{prefix}_fn": int(fn),
        f"{prefix}_tn": int(tn),
    }


def start_mlflow(experiment_name: str):
    if os.getenv("MLFLOW_DISABLED", "").lower() in {"1", "true", "yes"}:
        return None
    try:
        import mlflow  # noqa: PLC0415 - optional dependency
    except ImportError:
        logger.warning("mlflow not installed; skipping experiment tracking.")
        return None
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(experiment_name)
    return mlflow


def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


@dataclass
class Split:
    X_train: pd.DataFrame
    y_train: pd.Series
    groups_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    info: dict


def holdout_patients(visits: pd.DataFrame, test_size: float, random_state: int) -> set:
    """Patients held out for testing, stratified by whether they ever trigger."""
    _, test_idx = patient_holdout(
        visits[TARGET_COL].astype(int), visits[ID_COL], test_size, random_state
    )
    return set(visits[ID_COL].iloc[test_idx])


def make_split(rows: pd.DataFrame, exp: Experiment, test_patients: set) -> Split:
    is_test = rows[ID_COL].isin(test_patients)
    train, test = rows[~is_test], rows[is_test]
    if set(train[ID_COL]) & set(test[ID_COL]):
        raise RuntimeError("A patient appears in both train and test.")
    y_tr, y_te = train[exp.target].astype(int), test[exp.target].astype(int)
    return Split(
        X_train=train[exp.features],
        y_train=y_tr,
        groups_train=train[ID_COL],
        X_test=test[exp.features],
        y_test=y_te,
        info={
            "train_patients": int(train[ID_COL].nunique()),
            "test_patients": int(test[ID_COL].nunique()),
            "train_rows": len(train),
            "test_rows": len(test),
            "train_positives": int(y_tr.sum()),
            "test_positives": int(y_te.sum()),
        },
    )


def repeated_cv(estimator, split: Split, folds: int, seeds: list[int]) -> list[np.ndarray]:
    """Out-of-fold probabilities for each shuffle of patients into folds."""
    return [
        cross_val_predict(
            clone(estimator),
            split.X_train,
            split.y_train,
            groups=split.groups_train,
            cv=StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed),
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        for seed in seeds
    ]


def summarise(name, oof_runs, test_scores, split: Split, beta: float) -> dict:
    """Threshold from the first OOF run; PR AUC mean and spread over all runs."""
    threshold = best_threshold(split.y_train, oof_runs[0], beta)
    pr_aucs = [average_precision_score(split.y_train, oof) for oof in oof_runs]
    return {
        "model": name,
        "threshold": threshold,
        **score(split.y_train, oof_runs[0], threshold, beta, "cv"),
        "cv_pr_auc": float(np.mean(pr_aucs)),
        "cv_pr_auc_std": float(np.std(pr_aucs)),
        **score(split.y_test, test_scores, threshold, beta, "test"),
    }


def evaluate_baseline(split: Split, beta: float) -> dict:
    """Average follicle size as the score: no fitting, so CV is just the training rows."""
    size_tr = split.X_train["Avg_Follicle_Size_mm"].to_numpy()
    size_te = split.X_test["Avg_Follicle_Size_mm"].to_numpy()
    return summarise("Baseline: follicle size only", [size_tr], size_te, split, beta)


def fit_candidate(name, estimator, grid, split: Split, folds: int, seeds: list[int], beta):
    """Tune on training patients, evaluate with repeated grouped CV, score on test."""
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seeds[0])
    search = GridSearchCV(estimator, grid, cv=cv, scoring="average_precision", n_jobs=-1)
    search.fit(split.X_train, split.y_train, groups=split.groups_train)

    oof_runs = repeated_cv(search.best_estimator_, split, folds, seeds)
    test_scores = search.best_estimator_.predict_proba(split.X_test)[:, 1]
    row = summarise(name, oof_runs, test_scores, split, beta)
    row["best_params"] = json.dumps(search.best_params_, default=str)
    logger.info(
        "  %s: CV PR AUC %.3f +/- %.3f, test PR AUC %.3f",
        name,
        row["cv_pr_auc"],
        row["cv_pr_auc_std"],
        row["test_pr_auc"],
    )
    return search.best_estimator_, search.best_params_, row


def run_experiment(exp: Experiment, rows: pd.DataFrame, test_patients: set, params, mlflow):
    split = make_split(rows, exp, test_patients)
    logger.info("%s / %s: %s", exp.task, exp.feature_set, split.info)
    rs, beta, folds = params["random_state"], params["threshold_beta"], params["cv_folds"]
    seeds = [rs + i for i in range(params["cv_repeats"])]
    scale_pos_weight = float((split.y_train == 0).sum() / (split.y_train == 1).sum())

    results = [evaluate_baseline(split, beta)]
    fitted = {}
    for name, (estimator, grid) in candidates(rs, scale_pos_weight).items():
        model, best_params, row = fit_candidate(name, estimator, grid, split, folds, seeds, beta)
        results.append(row)
        run_id = None
        if mlflow:
            run_name = f"{exp.task}/{exp.feature_set}/{name}"
            with mlflow.start_run(run_name=run_name) as run:
                mlflow.set_tags({"task": exp.task, "feature_set": exp.feature_set})
                mlflow.log_params({**best_params, "threshold": row["threshold"], **split.info})
                mlflow.log_metrics({k: v for k, v in row.items() if isinstance(v, int | float)})
                run_id = run.info.run_id
        fitted[name] = (model, best_params, row, run_id)

    for result in results:
        result.update(task=exp.task, features=exp.feature_set)
    return split, results, fitted


@dataclass(frozen=True)
class Candidate:
    exp: Experiment
    split: Split
    name: str
    model: object
    best_params: dict
    row: dict
    run_id: str | None

    @property
    def rank(self) -> tuple[float, int]:
        return (round(self.row["cv_pr_auc"], 3), -len(self.exp.features))


def save_artifact(key, c: Candidate, data_md5, trained_at, models_dir, mlflow) -> dict:
    path = models_dir / SERVED_MODELS[key]
    ModelArtifact(
        key=key,
        name=f"Tuned {c.name}",
        task=c.exp.task,
        model=c.model,
        feature_columns=c.exp.features,
        threshold=c.row["threshold"],
        metadata={
            "trained_at": trained_at,
            "training_data_md5": data_md5,
            "feature_set": c.exp.feature_set,
            "best_params": c.best_params,
            "cv_pr_auc": c.row["cv_pr_auc"],
            "test_metrics": {k: v for k, v in c.row.items() if k.startswith("test_")},
            "split": c.split.info,
            "sklearn_version": sklearn.__version__,
            "xgboost_version": xgboost.__version__,
        },
    ).save(path)
    if c.run_id:
        with mlflow.start_run(run_id=c.run_id):
            mlflow.log_artifact(str(path))
    logger.info("Serving %s/%s/%s as %r", c.exp.task, c.exp.feature_set, c.name, key)
    return {
        "task": c.exp.task,
        "features": c.exp.feature_set,
        "model": c.name,
        "cv_pr_auc": c.row["cv_pr_auc"],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    params = yaml.safe_load(args.params.read_text())["train"]
    data_path = Path(params["dataset_path"])
    visits = add_trend_features(pd.read_csv(data_path))
    task_rows = {"current_visit": visits, "next_visit": add_next_visit_target(visits)}
    test_patients = holdout_patients(visits, params["test_size"], params["random_state"])

    mlflow = start_mlflow(params["experiment_name"])
    trained_at = datetime.now(UTC).isoformat(timespec="seconds")
    models_dir = Path(params["models_dir"])

    all_rows, metrics = [], {}
    chosen: dict[str, Candidate] = {}
    for exp in EXPERIMENTS:
        split, rows, fitted = run_experiment(
            exp, task_rows[exp.task], test_patients, params, mlflow
        )
        all_rows += rows
        task_metrics = metrics.setdefault(exp.task, {"split": split.info})
        task_metrics[exp.feature_set] = {
            r["model"]: {
                k: r[k]
                for k in r
                if k.startswith("test_") or k in {"threshold", "cv_pr_auc", "cv_pr_auc_std"}
            }
            for r in rows
        }
        for name, key in exp.serve.items():
            names = list(fitted) if name == BEST else [name]
            for n in names:
                c = Candidate(exp, split, n, *fitted[n])
                if key not in chosen or (name == BEST and c.rank > chosen[key].rank):
                    chosen[key] = c

    data_md5 = file_md5(data_path)
    served = {
        key: save_artifact(key, c, data_md5, trained_at, models_dir, mlflow)
        for key, c in chosen.items()
    }
    metrics["served"] = served

    results = pd.DataFrame(all_rows)
    first = ["task", "features", "model"]
    results = results[first + [c for c in results.columns if c not in first]]
    report_path = Path(params["report_path"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(report_path, index=False, float_format="%.4f", lineterminator="\n")
    Path(params["metrics_path"]).write_text(json.dumps(metrics, indent=2) + "\n")

    pd.set_option("display.width", 220)
    beta = params["threshold_beta"]
    summary_cols = [
        *first,
        "threshold",
        "cv_pr_auc",
        "cv_pr_auc_std",
        "test_pr_auc",
        "test_precision",
        "test_recall",
        f"test_f{beta:g}",
        "test_tp",
        "test_fp",
        "test_fn",
    ]
    print(results[summary_cols].round(3).to_string(index=False))
    print("Served:", served)


if __name__ == "__main__":
    main()
