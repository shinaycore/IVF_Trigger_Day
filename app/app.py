from flask import Flask, render_template, request, Response
import joblib
import pandas as pd
import os
import time
import numpy as np

from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST
)

app = Flask(__name__)

# ======================================================
# Prometheus Metrics
# ======================================================

prediction_requests = Counter(
    "prediction_requests_total",
    "Total number of prediction requests"
)

prediction_success = Counter(
    "prediction_success_total",
    "Total successful predictions"
)

prediction_failure = Counter(
    "prediction_failure_total",
    "Total failed prediction requests"
)

trigger_recommended = Counter(
    "trigger_recommended_total",
    "Number of Trigger Recommended predictions"
)

no_trigger = Counter(
    "no_trigger_total",
    "Number of No Trigger predictions"
)

prediction_duration = Histogram(
    "prediction_duration_seconds",
    "Time taken to generate a prediction"
)

prediction_confidence = Gauge(
    "prediction_confidence_percent",
    "Confidence score of the latest prediction"
)

# ======================================================
# Load Model
# ======================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATHS = {
    "dt": os.path.join(BASE_DIR, "models", "tuned_decision_tree.pkl"),
    "xgb": os.path.join(BASE_DIR, "models", "tuned_xgboost.pkl"),
}
ARTIFACTS = {key: joblib.load(path) for key, path in MODEL_PATHS.items()}
for artifact in ARTIFACTS.values():
    print(f"Loaded model: {artifact['model_name']}")

# ======================================================
# Routes
# ======================================================

@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    probability = None
    error = None
    form_values = {}
    artifact = ARTIFACTS["dt"]

    if request.method == "POST":

        prediction_requests.inc()
        start_time = time.time()

        try:

            form_values = {
                "age": request.form["age"],
                "amh": request.form["amh"],
                "day": request.form["day"],
                "follicle_size": request.form["follicle_size"],
                "follicle_count": request.form["follicle_count"],
                "estradiol": request.form["estradiol"],
                "progesterone": request.form["progesterone"],
                "model": request.form.get("model", "dt"),
            }

            if form_values["model"] not in ARTIFACTS:
                raise ValueError("Unknown model selection.")
            artifact = ARTIFACTS[form_values["model"]]
            model = artifact["model"]
            feature_columns = artifact["feature_columns"]

            input_data = {
                "Age": float(form_values["age"]),
                "AMH (ng/mL)": float(form_values["amh"]),
                "Day": float(form_values["day"]),
                "Avg_Follicle_Size_mm": float(form_values["follicle_size"]),
                "Follicle_Count": float(form_values["follicle_count"]),
                "Estradiol_pg_mL": float(form_values["estradiol"]),
                "Progesterone_ng_mL": float(form_values["progesterone"]),
            }

            input_df = pd.DataFrame([input_data])

            # Keep online inputs consistent with the training data transformations.
            preprocessing = artifact.get(
                "preprocessing",
                {"log1p_columns": ["Follicle_Count", "Estradiol_pg_mL"]},
            )
            for column in preprocessing["log1p_columns"]:
                input_df[column] = np.log1p(input_df[column])

            # Maintain the same feature order used during training
            input_df = input_df[feature_columns]

            pred = model.predict(input_df)[0]

            if hasattr(model, "predict_proba"):
                probability = round(
                    model.predict_proba(input_df)[0][1] * 100,
                    1
                )

                prediction_confidence.set(probability)

            if pred == 1:
                prediction = "Trigger Recommended"
                trigger_recommended.inc()
            else:
                prediction = "No Trigger"
                no_trigger.inc()

            prediction_success.inc()

        except Exception as e:

            prediction_failure.inc()
            error = f"Error: {str(e)}"

        finally:

            prediction_duration.observe(
                time.time() - start_time
            )

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability,
        error=error,
        form_values=form_values,
        model_name=artifact["model_name"],

        prometheus_url="http://localhost:9090",
        grafana_url="http://localhost:3000",
        metrics_url="http://localhost:5000/metrics"
    )

# ======================================================
# Prometheus Metrics Endpoint
# ======================================================

@app.route("/metrics")
def metrics():
    return Response(
        generate_latest(),
        mimetype=CONTENT_TYPE_LATEST
    )

# ======================================================
# Run Flask
# ======================================================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )
