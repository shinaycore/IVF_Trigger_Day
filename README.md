# IVF Trigger Day Prediction

An educational machine-learning decision-support project for predicting whether an IVF trigger is recommended. It is not clinical software and must not be used for patient-care decisions.

## Project layout

- `src/`: reproducible preprocessing, training, feature export, evaluation helpers, and lineage.
- `app/`: Flask prediction interface and Prometheus metrics endpoint.
- `feature_repo/`: Feast feature definitions.
- `Dataset/`: DVC-managed raw and processed data.
- `models/` and `reports/`: DVC pipeline outputs.
- `grafana/`, `prometheus.yml`, and `docker-compose.yml`: operational tooling.

## Reproduce the ML pipeline

```powershell
pip install -r requirements.txt -r requirements-mlops.txt
dvc pull
dvc repro
```

`dvc repro` runs preprocessing then model training. Training records experiment parameters, metrics, and model artifacts in MLflow. Set `MLFLOW_TRACKING_URI` to use a remote MLflow server; otherwise a local SQLite database is used. To emit lineage events to Marquez, set both `LINEAGE_ENABLED=true` and `OPENLINEAGE_URL=http://localhost:5001/api/v1/lineage`.

## Run the platform

```powershell
docker compose up --build
```

The app is at `http://localhost:5000`, Prometheus at `:9090`, Grafana at `:3000`, MLflow at `:5002`, and Marquez at `:5001`.

## Feast (local feature store)

```powershell
python src/export_features.py
Set-Location feature_repo
feast apply
feast materialize-incremental (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ss")
```

The app accepts live clinical values, so it deliberately does not retrieve historic patient features from Feast. Add identity, consent, access-control, and a valid event timestamp before connecting a real clinical feature store to serving.
