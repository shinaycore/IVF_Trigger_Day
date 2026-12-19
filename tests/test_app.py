from conftest import EARLY_VISIT, GROWING_SERIES, MATURE_VISIT
from ivf_trigger.app import create_app


def test_health(client):
    body = client.get("/healthz").get_json()
    assert body["status"] == "ok"
    assert body["models"] == ["dt", "forecast", "xgb"]


def test_api_predicts_trigger_for_mature_follicles(client):
    body = client.post("/api/v1/predict", json={**MATURE_VISIT, "model": "xgb"}).get_json()
    assert body["trigger_recommended"] is True
    assert body["model"]["key"] == "xgb"
    assert 0 <= body["probability"] <= 1


def test_api_uses_default_model(client):
    body = client.post("/api/v1/predict", json=EARLY_VISIT).get_json()
    assert body["trigger_recommended"] is False
    assert body["model"]["key"] == "dt"


def test_api_rejects_invalid_input_with_field_details(client):
    response = client.post("/api/v1/predict", json={**MATURE_VISIT, "estradiol": -5})
    assert response.status_code == 422
    assert response.get_json()["details"][0]["field"] == "estradiol"


def test_api_rejects_unknown_model_and_non_json(client):
    assert client.post("/api/v1/predict", json={**MATURE_VISIT, "model": "gpt"}).status_code == 400
    assert client.post("/api/v1/predict", data="age=3").status_code == 400


def test_models_endpoint_lists_tasks_and_thresholds(client):
    models = {m["key"]: m for m in client.get("/api/v1/models").get_json()}
    assert set(models) == {"dt", "xgb", "forecast"}
    assert models["dt"]["task"] == "current_visit"
    assert models["forecast"]["task"] == "next_visit"
    assert "visit_number" in models["forecast"]["features"]


def test_single_visit_endpoint_refuses_the_forecast_model(client):
    response = client.post("/api/v1/predict", json={**EARLY_VISIT, "model": "forecast"})
    assert response.status_code == 400


def test_series_returns_current_and_next_visit(client):
    body = client.post("/api/v1/predict/series", json={"visits": GROWING_SERIES}).get_json()
    assert body["visits_used"] == 3
    assert body["current_visit"]["trigger_recommended"] is False
    assert body["next_visit"]["task"] == "next_visit"
    assert isinstance(body["next_visit"]["trigger_likely_next_visit"], bool)


def test_series_skips_forecast_when_trigger_is_due_now(client):
    visits = [*GROWING_SERIES, {**MATURE_VISIT, "day": 11}]
    body = client.post("/api/v1/predict/series", json={"visits": visits}).get_json()
    assert body["current_visit"]["trigger_recommended"] is True
    assert body["next_visit"] is None


def test_series_validation_errors(client):
    response = client.post("/api/v1/predict/series", json={"visits": []})
    assert response.status_code == 422
    bad = [GROWING_SERIES[0], {**GROWING_SERIES[1], "estradiol": -1}]
    details = client.post("/api/v1/predict/series", json={"visits": bad}).get_json()["details"]
    assert details[0]["field"] == "visits.1.estradiol"


def test_form_shows_prediction(client):
    page = client.post("/", data={**MATURE_VISIT, "model": "dt"})
    assert page.status_code == 200
    assert b"Trigger Recommended" in page.data


def test_form_shows_readable_validation_error(client):
    page = client.post("/", data={**MATURE_VISIT, "age": "abc"})
    assert page.status_code == 422
    assert b"Age:" in page.data


def test_metrics_count_outcomes_and_errors(client):
    client.post("/api/v1/predict", json=MATURE_VISIT)
    client.post("/api/v1/predict", json={**MATURE_VISIT, "day": 99})
    text = client.get("/metrics").get_data(as_text=True)
    assert 'ivf_predictions_total{model="dt",outcome="trigger"} 1.0' in text
    assert 'ivf_prediction_errors_total{reason="validation"} 1.0' in text
    assert "ivf_model_info" in text


def test_metrics_label_forecasts_separately(client):
    client.post("/api/v1/predict/series", json={"visits": GROWING_SERIES})
    text = client.get("/metrics").get_data(as_text=True)
    assert 'model="forecast",outcome="' in text
    assert "_next_visit" in text


def test_form_shows_disclaimer_and_hides_unconfigured_monitoring_links(client, monkeypatch):
    monkeypatch.delenv("GRAFANA_URL", raising=False)
    monkeypatch.delenv("PROMETHEUS_URL", raising=False)
    page = client.get("/").get_data(as_text=True)
    assert "Demo only" in page
    assert "Open Grafana" not in page
    assert "Open Prometheus" not in page


def test_form_shows_monitoring_links_when_configured(models_dir, monkeypatch):
    monkeypatch.setenv("GRAFANA_URL", "http://grafana.example")
    monkeypatch.setenv("PROMETHEUS_URL", "http://prometheus.example")
    page = create_app(models_dir).test_client().get("/").get_data(as_text=True)
    assert 'href="http://grafana.example"' in page
    assert 'href="http://prometheus.example"' in page
