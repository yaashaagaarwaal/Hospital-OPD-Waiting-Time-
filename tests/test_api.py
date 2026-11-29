"""Service tests use synthetic data; no CSVs or real champion are required."""

import json
from unittest.mock import Mock

from fastapi.testclient import TestClient
import joblib
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from app.main import FEATURES, create_app


@pytest.fixture
def payload():
    return {
        "patients_ahead": 20,
        "doctors_on_duty": 2,
        "arrival_hour": 10,
        "avg_consult_min": 8.0,
        "lab_tests_pending": 2,
        "distance_km": 5.0,
        "department": "General",
        "wing": "Old Wing",
    }


@pytest.fixture
def model_path(tmp_path, payload):
    rows = [dict(payload, patients_ahead=n) for n in (0, 10, 20, 30)]
    preprocessing = ColumnTransformer([
        ("numeric", "passthrough", list(FEATURES[:6])),
        ("categories", OneHotEncoder(handle_unknown="ignore"), list(FEATURES[6:])),
    ])
    pipeline = Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", LinearRegression()),
    ])
    pipeline.fit(pd.DataFrame(rows), [0.0, 40.0, 80.0, 120.0])
    path = tmp_path / "model.joblib"
    joblib.dump(pipeline, path)
    return path


@pytest.fixture
def client(model_path):
    with TestClient(create_app(model_path)) as client:
        yield client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_loads_pipeline_and_returns_minutes(client, payload):
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["prediction"] == pytest.approx(80.0)


@pytest.mark.parametrize("field,value", [
    ("patients_ahead", 151),
    ("lab_tests_pending", -1),
    ("doctors_on_duty", 0),
    ("arrival_hour", 24),
    ("avg_consult_min", 0),
    ("distance_km", -1),
    ("department", "Gen."),
    ("wing", "Unknown"),
])
def test_invalid_requests_never_reach_model(client, payload, field, value):
    model = Mock()
    client.app.state.model = model
    response = client.post("/predict", json=dict(payload, **{field: value}))
    assert response.status_code == 422
    model.predict.assert_not_called()


@pytest.mark.parametrize("field", FEATURES)
def test_each_field_is_required(client, payload, field):
    payload.pop(field)
    assert client.post("/predict", json=payload).status_code == 422


def test_extra_fields_are_rejected(client, payload):
    assert client.post("/predict", json=dict(payload, wait_min=123)).status_code == 422


def test_client_rule_boundaries_are_accepted(client, payload):
    response = client.post("/predict", json=dict(payload, patients_ahead=150, lab_tests_pending=0))
    assert response.status_code == 200


def test_features_reach_model_in_contract_order(client, payload):
    model = Mock()
    model.predict.return_value = [12.5]
    client.app.state.model = model
    assert client.post("/predict", json=payload).json() == {"prediction": 12.5}
    frame = model.predict.call_args.args[0]
    assert list(frame.columns) == list(FEATURES)
    assert frame.to_dict(orient="records") == [payload]


def test_json_logging_goes_to_stdout_without_patient_inputs(model_path, payload, capsys):
    with TestClient(create_app(model_path)) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 200
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["event"] == "prediction"
    assert record["prediction"] == pytest.approx(80.0)
    assert record["latency_ms"] >= 0
    assert not set(payload).intersection(record)


def test_missing_model_stops_startup(tmp_path):
    with pytest.raises(RuntimeError, match="Complete Part 2"):
        with TestClient(create_app(tmp_path / "missing.joblib")):
            pytest.fail("The service must not start without its champion")


def test_invalid_artifact_stops_startup(tmp_path):
    path = tmp_path / "invalid.joblib"
    joblib.dump({"not": "a pipeline"}, path)
    with pytest.raises(RuntimeError, match="predict"):
        with TestClient(create_app(path)):
            pytest.fail("The service must reject an invalid artifact")


@pytest.mark.parametrize("output", [[float("nan")], [float("inf")]])
def test_invalid_model_output_returns_controlled_error(client, payload, output):
    model = Mock()
    model.predict.return_value = output
    client.app.state.model = model
    response = client.post("/predict", json=payload)
    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction failed"}


def test_prediction_error_does_not_expose_model_details(client, payload):
    model = Mock()
    model.predict.side_effect = ValueError("private model details")
    client.app.state.model = model
    response = client.post("/predict", json=payload)
    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction failed"}
