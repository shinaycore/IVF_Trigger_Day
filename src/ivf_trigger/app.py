"""Flask service: HTML form, JSON prediction API, health check and Prometheus metrics.

Run locally with `flask --app ivf_trigger.app run`; in Docker it runs under gunicorn.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import ValidationError

from . import __version__
from .inference import (
    CURRENT_VISIT,
    DEFAULT_MODEL,
    FORECAST_MODEL,
    NEXT_VISIT,
    ModelArtifact,
    Prediction,
    VisitInput,
    VisitSeries,
    load_models,
)

logger = logging.getLogger(__name__)

FIELD_LABELS = {
    "age": "Age",
    "amh": "AMH",
    "day": "Stimulation day",
    "follicle_size": "Average follicle size",
    "follicle_count": "Follicle count",
    "estradiol": "Estradiol",
    "progesterone": "Progesterone",
}


class Metrics:
    """Prometheus metrics on a registry owned by one app instance."""

    def __init__(self, models: dict[str, ModelArtifact]):
        self.registry = CollectorRegistry()
        self.predictions = Counter(
            "ivf_predictions_total",
            "Predictions served, by model and outcome.",
            ["model", "outcome"],
            registry=self.registry,
        )
        self.errors = Counter(
            "ivf_prediction_errors_total",
            "Rejected or failed prediction requests.",
            ["reason"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "ivf_prediction_latency_seconds",
            "Time to validate and score one request.",
            ["model"],
            registry=self.registry,
            buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1),
        )
        # Distribution of scores: a shift here is an early sign of input drift.
        self.probability = Histogram(
            "ivf_prediction_probability",
            "Predicted probability of a trigger.",
            ["model"],
            registry=self.registry,
            buckets=tuple(i / 10 for i in range(1, 11)),
        )
        info = Gauge(
            "ivf_model_info",
            "Loaded model metadata (value is always 1).",
            ["model", "name", "trained_at", "threshold"],
            registry=self.registry,
        )
        for key, artifact in models.items():
            info.labels(
                key,
                artifact.name,
                artifact.metadata.get("trained_at", "unknown"),
                f"{artifact.threshold:.4f}",
            ).set(1)


def _error_messages(exc: ValidationError) -> list[str]:
    messages = []
    for err in exc.errors():
        field = str(err["loc"][0]) if err["loc"] else "input"
        messages.append(f"{FIELD_LABELS.get(field, field)}: {err['msg']}")
    return messages


def _validation_details(exc: ValidationError) -> list[dict]:
    return [{"field": ".".join(map(str, e["loc"])), "message": e["msg"]} for e in exc.errors()]


def create_app(models_dir: str | Path | None = None) -> Flask:
    app = Flask(__name__)
    models_dir = Path(models_dir or os.getenv("IVF_MODELS_DIR", "models"))
    models = load_models(models_dir)
    # Models that score a single visit; the forecast model needs the visit history.
    visit_models = {k: a for k, a in models.items() if a.task == CURRENT_VISIT}
    forecaster = models[FORECAST_MODEL]
    metrics = Metrics(models)

    links = {
        # Only shown when set (docker compose sets them); hidden on a public deploy.
        "grafana_url": os.getenv("GRAFANA_URL"),
        "prometheus_url": os.getenv("PROMETHEUS_URL"),
        "metrics_url": "/metrics",
    }

    def record(prediction: Prediction, started: float) -> None:
        key = prediction.model_key
        metrics.latency.labels(key).observe(time.perf_counter() - started)
        metrics.probability.labels(key).observe(prediction.probability)
        outcome = "trigger" if prediction.positive else "no_trigger"
        if prediction.task == NEXT_VISIT:
            outcome += "_next_visit"
        metrics.predictions.labels(key, outcome).inc()

    def pop_model(payload: dict) -> str:
        model_key = payload.pop("model", DEFAULT_MODEL) or DEFAULT_MODEL
        if model_key not in visit_models:
            metrics.errors.labels("unknown_model").inc()
            raise KeyError(model_key)
        return model_key

    def validate(schema, payload: dict):
        try:
            return schema.model_validate(payload)
        except ValidationError:
            metrics.errors.labels("validation").inc()
            raise

    def run_prediction(payload: dict) -> dict:
        """Validate and score one visit. Raises KeyError or ValidationError."""
        payload = dict(payload)
        model_key = pop_model(payload)
        started = time.perf_counter()
        prediction = visit_models[model_key].predict(validate(VisitInput, payload))
        record(prediction, started)
        return prediction.to_dict()

    def run_series_prediction(payload: dict) -> dict:
        """Score the latest visit now, and forecast the next visit from the history."""
        payload = dict(payload)
        model_key = pop_model(payload)
        started = time.perf_counter()
        series = validate(VisitSeries, payload)
        current = visit_models[model_key].predict(series.visits[-1])
        record(current, started)
        result = {"visits_used": len(series.visits), "current_visit": current.to_dict()}
        if current.positive:
            # The forecast model never saw trigger-day visits in training.
            result["next_visit"] = None
            result["note"] = "Trigger is recommended at this visit, so no forecast is made."
        else:
            started = time.perf_counter()
            forecast = forecaster.predict_series(series)
            record(forecast, started)
            result["next_visit"] = forecast.to_dict()
        return result

    def json_endpoint(handler):
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            metrics.errors.labels("bad_request").inc()
            return jsonify(error="Request body must be a JSON object."), 400
        try:
            return jsonify(handler(payload))
        except KeyError:
            return jsonify(error=f"Unknown model. Choose one of: {sorted(visit_models)}."), 400
        except ValidationError as exc:
            return jsonify(error="Invalid input.", details=_validation_details(exc)), 422

    @app.route("/", methods=["GET", "POST"])
    def index():
        form_values: dict = {}
        result, errors, status = None, [], 200
        if request.method == "POST":
            form_values = request.form.to_dict()
            try:
                result = run_prediction(form_values)
            except KeyError:
                errors, status = ["Unknown model selection."], 400
            except ValidationError as exc:
                errors, status = _error_messages(exc), 422
            except Exception:
                logger.exception("Prediction failed")
                metrics.errors.labels("internal").inc()
                errors, status = ["Something went wrong while predicting. Please try again."], 500
        return render_template(
            "index.html",
            result=result,
            errors=errors,
            form_values=form_values,
            models=visit_models.values(),
            selected_model=form_values.get("model", DEFAULT_MODEL),
            **links,
        ), status

    @app.post("/api/v1/predict")
    def api_predict():
        return json_endpoint(run_prediction)

    @app.post("/api/v1/predict/series")
    def api_predict_series():
        return json_endpoint(run_series_prediction)

    @app.get("/api/v1/models")
    def api_models():
        return jsonify(
            [
                {
                    "key": a.key,
                    "name": a.name,
                    "task": a.task,
                    "features": a.feature_columns,
                    "threshold": a.threshold,
                    "trained_at": a.metadata.get("trained_at"),
                    "test_metrics": a.metadata.get("test_metrics", {}),
                    "default": a.key == DEFAULT_MODEL,
                }
                for a in models.values()
            ]
        )

    @app.get("/healthz")
    def healthz():
        return jsonify(status="ok", version=__version__, models=sorted(models))

    @app.get("/metrics")
    def prometheus_metrics():
        return Response(generate_latest(metrics.registry), mimetype=CONTENT_TYPE_LATEST)

    @app.errorhandler(500)
    def internal_error(_exc):
        metrics.errors.labels("internal").inc()
        return jsonify(error="Internal server error."), 500

    return app


def main() -> None:
    """Development server. Use gunicorn in production (see Dockerfile)."""
    logging.basicConfig(level=logging.INFO)
    create_app().run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")))


if __name__ == "__main__":
    main()
