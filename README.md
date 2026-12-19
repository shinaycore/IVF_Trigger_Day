# IVF Trigger Day Prediction

[![CI](https://github.com/shinaycore/IVF_Trigger_Day/actions/workflows/ci.yml/badge.svg)](https://github.com/shinaycore/IVF_Trigger_Day/actions/workflows/ci.yml)

An end-to-end ML project for IVF stimulation monitoring. At each visit it predicts (1) whether a trigger injection is recommended now and (2) whether the trigger is likely at the next visit, so a clinic can plan ahead. It covers data cleaning, leakage-free evaluation, a reproducible DVC pipeline, experiment tracking with MLflow, a validated Flask API, and Prometheus/Grafana monitoring.

> **Not clinical software.** This is an educational project on a small, probably synthetic dataset. It must not be used for patient care. See the [model card](docs/model_card.md).

## Highlights

- **Patient-level evaluation.** The data has 3–7 visits per patient, so every split groups by patient (`StratifiedGroupKFold`). An earlier row-level split let the same patient appear in train and test.
- **Data cleaning that fixes errors within each patient.** IDs are normalised, AMH is filled from the patient's own visits, and measurement spikes are interpolated from neighbouring visits. Implausible labels are dropped. Every change is logged in a report.
- **Two tasks, one patient split.** "Trigger now?" and "trigger at the next visit?" are trained and tested on the same held-out patients.
- **Ablation before adding complexity.** Trend features (growth rates across a patient's visits) were tested against visit-only features. They did not help, so the simpler model is served. A test proves the trend features never use future visits.
- **A baseline to beat.** Every model is compared with a one-feature rule (follicle size alone) using the same threshold selection.
- **A decision threshold chosen for the use case.** Each model's threshold maximises F2 on out-of-fold predictions, because missing a trigger day costs more than an extra scan. The served models use that saved threshold, not 0.5.
- **Production-style serving.** A JSON API with schema validation (pydantic), a health check, gunicorn, a non-root container and Prometheus metrics, including a prediction-probability histogram for drift monitoring.
- **Uncertainty shown.** Grouped cross-validation is repeated over 5 patient shuffles and reported as mean ± spread.
- **Reproducible.** `dvc repro` rebuilds everything from the raw CSV. Library versions are pinned. CI reruns the pipeline, runs the tests and smoke-tests the Docker image.

## Results

The held-out test set is 30 patients. "CV" is grouped cross-validation on the 120 training patients, repeated over 5 shuffles (mean ± spread). Models are chosen on CV, not on the small test set.

### Task 1: is a trigger recommended at this visit?

Test set: 147 visits, 9 trigger days.

| Model | CV PR AUC | Test PR AUC | Test precision | Test recall | Missed | False alarms |
|---|---|---|---|---|---|---|
| Baseline: follicle size only | 0.55 | 0.46 | 0.53 | 1.00 | 0 | 8 |
| Logistic regression | 0.82 ± 0.01 | 0.90 | 0.75 | 1.00 | 0 | 3 |
| **Decision tree** (served, default) | 0.96 ± 0.03 | 1.00 | 1.00 | 1.00 | 0 | 0 |
| Random forest | 1.00 ± 0.01 | 1.00 | 1.00 | 1.00 | 0 | 0 |
| **XGBoost** (served) | 0.99 ± 0.01 | 1.00 | 1.00 | 1.00 | 0 | 0 |

After cleaning, this label is almost exactly "average follicle size > 17 mm and follicle count ≥ 8", which misclassifies only 4 of 729 visits. The trees recover that rule. With 9 positive test visits, the perfect test scores carry wide uncertainty.

### Task 2: will the next visit be the trigger day?

Test set: 117 visits with a following visit, 9 of them the day before a trigger. Base rate: 7%.

| Model | Visit features: CV PR AUC | + trend features: CV PR AUC |
|---|---|---|
| Baseline: follicle size only | 0.33 | 0.33 |
| **Logistic regression** (served) | **0.52 ± 0.01** | 0.50 ± 0.02 |
| Decision tree | 0.41 ± 0.05 | 0.39 ± 0.08 |
| Random forest | 0.48 ± 0.04 | 0.52 ± 0.02 |
| XGBoost | 0.50 ± 0.04 | 0.50 ± 0.05 |

The served forecaster is logistic regression on visit features. It scores 0.49 PR AUC on the test patients, with 8 of 9 next-day triggers caught and 13 false alarms, against 0.35 for the baseline. It ranks visits about 7 times better than chance. The ceiling is the data itself: among visits with 14–17 mm follicles, only 20–30% are followed by a trigger the next day.

**Ablation result: trend features do not help.** Growth rates (averaged since the first visit), projected next-day size, estradiol growth and the visit number scored 0.52 at best, against 0.52 for visit features alone. The selection rule prefers the smaller feature set on a tie, so the simpler model is served. The trend pipeline stays in the code, tested and available for richer data.

Full metrics are in [`reports/`](reports/).

## Architecture

```mermaid
flowchart LR
    raw[(Raw CSV<br/>DVC)] --> pre[preprocess<br/>clean + report]
    pre --> data[(Clean CSV)]
    data --> train[train<br/>grouped CV, threshold]
    train --> models[(Model artifacts<br/>dt, xgb, forecast)]
    train --> mlflow[MLflow]
    train --> reports[reports/*.json, *.csv]
    models --> app[Flask + gunicorn<br/>/api/v1/predict]
    app --> prom[Prometheus] --> grafana[Grafana]
```

## Quickstart

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -c constraints.txt -e ".[train,dev]"

dvc pull          # fetch the raw data and trained models
dvc repro         # optional: rebuild data, models and reports from the raw CSV
pytest            # run the tests
```

Run the app locally at http://127.0.0.1:5000:

```bash
flask --app "ivf_trigger.app:create_app()" run
```

Or start the full platform (app, MLflow, Prometheus, Grafana):

```bash
cp .env.example .env               # then set GRAFANA_ADMIN_PASSWORD
docker compose up --build
```

| Service | URL |
|---|---|
| App | http://localhost:5000 |
| MLflow | http://localhost:5002 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

To log training runs to the MLflow container, set `MLFLOW_TRACKING_URI=http://localhost:5002` before `dvc repro`. Without it, runs go to a local `mlflow.db`. `MLFLOW_DISABLED=true` turns tracking off.

## Deployment

CI builds the image, smoke-tests it with the limits of a Render free instance (512 MB RAM, 0.1 CPU, `PORT=10000`), and only then pushes it to the GitHub Container Registry as `ghcr.io/shinaycore/ivf_trigger_day` (tagged `latest` and with the commit SHA). The public deploy runs that tested image; Prometheus, Grafana and MLflow stay local, so their links are hidden unless `GRAFANA_URL` and `PROMETHEUS_URL` are set.

To deploy on [Render](https://render.com):

1. Make the package public once: GitHub → your profile → **Packages** → `ivf_trigger_day` → **Package settings** → **Change visibility** → Public.
2. In Render, choose **New → Blueprint**, select this repository, and apply `render.yaml`. It creates a free web service from the image, with a health check on `/healthz`.
3. Optional, for automatic deploys: copy the service's **Deploy Hook** URL (Settings) into a GitHub repository secret named `RENDER_DEPLOY_HOOK_URL`. CI then redeploys after each green build on `main`, pinned to that commit's image. Without it, use **Manual Deploy → Deploy latest reference** in Render.

A free instance sleeps after 15 minutes without traffic, and the first request after that takes about a minute while it starts and loads the models.

## API

Score one visit:

```bash
curl -X POST http://localhost:5000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 33, "amh": 2.5, "day": 11, "follicle_size": 18.5,
       "follicle_count": 10, "estradiol": 1800, "progesterone": 0.6, "model": "dt"}'
```

```json
{
  "trigger_recommended": true,
  "label": "Trigger Recommended",
  "task": "current_visit",
  "probability": 1.0,
  "threshold": 0.9605,
  "model": {"key": "dt", "name": "Tuned Decision Tree"}
}
```

Send a patient's visits so far (oldest first) to get the current-visit result plus a next-visit forecast:

```bash
curl -X POST http://localhost:5000/api/v1/predict/series \
  -H "Content-Type: application/json" \
  -d '{"visits": [
        {"age": 33, "amh": 2.5, "day": 8,  "follicle_size": 12.0, "follicle_count": 10, "estradiol": 600,  "progesterone": 0.5},
        {"age": 33, "amh": 2.5, "day": 9,  "follicle_size": 14.0, "follicle_count": 10, "estradiol": 900,  "progesterone": 0.5},
        {"age": 33, "amh": 2.5, "day": 10, "follicle_size": 15.5, "follicle_count": 10, "estradiol": 1300, "progesterone": 0.5}
      ]}'
```

```json
{
  "visits_used": 3,
  "current_visit": {"trigger_recommended": false, "label": "No Trigger", "probability": 0.0, "...": "..."},
  "next_visit": {
    "trigger_likely_next_visit": true,
    "label": "Trigger likely at next visit",
    "task": "next_visit",
    "probability": 0.9815,
    "threshold": 0.5743,
    "model": {"key": "forecast", "name": "Tuned Logistic Regression"}
  }
}
```

If a trigger is recommended at the current visit, `next_visit` is `null`: the forecaster was never trained on trigger-day visits. Forecast scores rank visits well but are not calibrated probabilities, because the model was trained with balanced class weights.

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/predict` | Score one visit. `model` is `dt` (default) or `xgb`. Invalid input returns 422 with per-field details. |
| `POST /api/v1/predict/series` | Score the latest of up to 30 visits and forecast the next visit. Visit days must strictly increase. |
| `GET /api/v1/models` | Served models with their task, features, threshold, training time and test metrics. |
| `GET /healthz` | Health check used by Docker. |
| `GET /metrics` | Prometheus metrics. Forecasts are counted with `outcome="..._next_visit"`. |
| `GET /` | HTML form (single visit). |

## Data cleaning

The raw file has 739 rows: daily visits (days 6–12) for 150 patients. `src/ivf_trigger/preprocess.py` works within each patient's own visits, so no information moves between patients.

| Issue | Rows | Fix |
|---|---|---|
| Lowercase IDs splitting one patient in two (`p0034` / `P0034`) | 15 | Upper-case and strip IDs |
| Exact duplicate rows | 7 | Dropped |
| Missing AMH | 22 | Filled from the same patient's other visits (AMH is a baseline value) |
| Follicle count of 55 next to visits of 3–12 | 3 | Interpolated from neighbouring visits |
| Estradiol about 10x too high (14,220–22,150 pg/mL) | 3 | Interpolated from neighbouring visits |
| Trigger labelled at day 6–7 with 9–12 mm follicles | 3 | Dropped as label errors |

A spike must be both several times larger and much larger in absolute terms than the patient's neighbouring visits. A ratio alone would flag normal rises from the 50 pg/mL estradiol assay floor. All thresholds are in [`params.yaml`](params.yaml), and every change is listed in [`reports/preprocessing_summary.json`](reports/preprocessing_summary.json).

## Project structure

```
src/ivf_trigger/
  features.py      column names, leakage-safe trend features, next-visit target
  preprocess.py    cleaning (DVC stage: preprocess)
  train.py         both tasks, ablation, repeated grouped CV, threshold, model selection
  inference.py     input schema, model artifact format, prediction
  app.py           Flask app factory: form, JSON API, health, metrics
tests/             unit, API and pipeline-output tests
notebooks/         first-iteration exploration (superseded; kept for the record)
docs/              model card and project slides
reports/           metrics and cleaning report written by the pipeline
grafana/, prometheus.yml, docker-compose.yml   monitoring stack
dvc.yaml, params.yaml, dvc.lock                pipeline definition and lock
Dockerfile, render.yaml                        container image and Render deployment
```

## Design decisions

- **Why PR AUC and F2, not accuracy?** Only 6% of visits are positive, so predicting "no trigger" always would score 94% accuracy. PR AUC measures ranking of the rare class, and F2 sets the operating point toward recall.
- **Why serve the forecaster without trend features?** The ablation showed no gain (0.52 either way, well inside the spread between shuffles). Extra features that don't help still cost data requirements, complexity and drift surface, so the tie goes to the simpler model. The selection rule is written into `train.py`, not picked by hand.
- **Why choose models on CV, not on the test set?** With 9 positive test visits, test scores swing widely. For example, the forecast random forest scored 0.78 on test but 0.48 in CV. Choosing on test would mean fitting noise.
- **Why serve a decision tree by default?** It matches the best models on held-out data and can be read as a few rules, which matters for a clinical-style audience.
- **Why one gunicorn worker?** Prometheus counters live in process memory, so several worker processes would each report partial counts. Scaling out would use more containers, or `prometheus_client`'s multiprocess mode.
- **Why is the DVC remote inside the repo (`dvc-storage/`)?** So anyone can `dvc pull` without cloud credentials. That is acceptable for 200 KB of synthetic data. A real project would use an S3/GCS remote.

## Next steps

- Report confidence intervals (bootstrapped by patient) instead of point estimates.
- Calibrate the forecaster (for example isotonic, fitted on out-of-fold scores) so its score reads as a probability.
- Revisit trend features on real data. The synthetic growth curves here are noisy and short (3–7 visits), which may be why trends add nothing.
- Add a visit-history mode to the HTML form; today it lives only in the API.

## License

[MIT](LICENSE)
