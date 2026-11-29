import json
import logging
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from app.jsonlog import JsonFormatter, get_logger
from app.main import FEATURES, create_app
from app.schemas import PredictRequest

GOOD = {
    "patients_ahead": 20,
    "doctors_on_duty": 3,
    "arrival_hour": 10,
    "avg_consult_min": 10.0,
    "lab_tests_pending": 5,
    "distance_km": 12.5,
    "department": "General",
    "wing": "Old Wing",
}


@pytest.fixture
def model_path(tmp_path):
    """Fit a temporary pipeline; tests never need the champion or CSV files."""
    rows = pd.DataFrame([{**GOOD, "patients_ahead": n} for n in (0, 10, 20, 30)])
    preprocessor = ColumnTransformer([
        ("numeric", "passthrough", FEATURES[:6]),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), FEATURES[6:]),
    ])
    pipeline = Pipeline([("preprocessor", preprocessor), ("regressor", LinearRegression())])
    pipeline.fit(rows, [5.0, 45.0, 85.0, 125.0])
    path = tmp_path / "model.joblib"
    joblib.dump(pipeline, path)
    return path


@pytest.fixture
def client(model_path):
    with TestClient(create_app(model_path)) as c:
        yield c


def test_health_is_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_returns_pipeline_prediction_in_minutes(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    assert r.json() == {"prediction": pytest.approx(85.0)}


@pytest.mark.parametrize("field,value", [
    ("patients_ahead", 151),
    ("patients_ahead", -1),
    ("lab_tests_pending", -1),
    ("department", "Gen."),
    ("wing", "North Wing"),
    ("arrival_hour", 24),
    ("doctors_on_duty", 0),
    ("avg_consult_min", 0),
    ("distance_km", -1),
    ("avg_consult_min", "NaN"),
    ("avg_consult_min", "Infinity"),
    ("distance_km", "NaN"),
    ("distance_km", "Infinity"),
])
def test_invalid_requests_are_rejected_before_inference(client, field, value):
    model = Mock()
    client.app.state.model = model
    response = client.post("/predict", json={**GOOD, field: value})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]
    model.predict.assert_not_called()


def test_rule_boundaries_are_still_accepted(client):
    r = client.post("/predict", json={**GOOD, "patients_ahead": 150, "lab_tests_pending": 0})
    assert r.status_code == 200


@pytest.mark.parametrize("field", list(GOOD))
def test_every_field_is_required(client, field):
    body = {k: v for k, v in GOOD.items() if k != field}
    assert client.post("/predict", json=body).status_code == 422


def test_unknown_field_is_rejected(client):
    assert client.post("/predict", json={**GOOD, "wait_min": 30}).status_code == 422


def test_schema_documents_both_client_rules():
    schema = PredictRequest.model_json_schema()
    assert schema["properties"]["patients_ahead"]["maximum"] == 150
    assert schema["properties"]["lab_tests_pending"]["minimum"] == 0
    assert set(schema["required"]) == set(GOOD)
    assert schema["additionalProperties"] is False


def test_model_receives_exactly_the_eight_feature_columns(client):
    model = Mock()
    model.predict.return_value = [42.0]
    client.app.state.model = model
    response = client.post("/predict", json=GOOD)
    assert response.json() == {"prediction": 42.0}
    row = model.predict.call_args.args[0]
    assert list(row.columns) == FEATURES
    assert row.to_dict(orient="records") == [GOOD]


def test_model_is_loaded_once_at_startup(model_path, monkeypatch):
    loader = Mock(wraps=joblib.load)
    monkeypatch.setattr("app.main.joblib.load", loader)
    application = create_app(model_path)
    with TestClient(application) as client:
        assert client.post("/predict", json=GOOD).status_code == 200
        assert client.post("/predict", json=GOOD).status_code == 200
        loader.assert_called_once_with(model_path)
    assert not hasattr(application.state, "model")


def test_missing_model_prevents_startup(tmp_path):
    with pytest.raises(RuntimeError, match="Champion model missing"):
        with TestClient(create_app(tmp_path / "missing.joblib")):
            pytest.fail("A service without its model must not start")


def test_unreadable_model_prevents_startup(tmp_path):
    path = tmp_path / "corrupt.joblib"
    path.write_bytes(b"not a serialized model")
    with pytest.raises(RuntimeError, match="Unable to load champion"):
        with TestClient(create_app(path)):
            pytest.fail("A corrupt model must not start")


def test_artifact_without_predict_prevents_startup(tmp_path):
    path = tmp_path / "invalid.joblib"
    joblib.dump({"not": "a model"}, path)
    with pytest.raises(RuntimeError, match="predict"):
        with TestClient(create_app(path)):
            pytest.fail("An invalid artifact must not start")


@pytest.mark.parametrize("output", [[float("nan")], [float("inf")], []])
def test_invalid_predictions_return_a_controlled_error(client, output):
    model = Mock()
    model.predict.return_value = output
    client.app.state.model = model
    response = client.post("/predict", json=GOOD)
    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction failed"}


def test_model_errors_do_not_expose_internal_details(client):
    model = Mock()
    model.predict.side_effect = ValueError("private model internals")
    client.app.state.model = model
    response = client.post("/predict", json=GOOD)
    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction failed"}


def test_predictions_log_json_to_stdout_without_request_features(model_path):
    # A subprocess checks real stdout without pytest's logging interception.
    script = """
import json
import sys
from fastapi.testclient import TestClient
from app.main import create_app
with TestClient(create_app(sys.argv[1])) as client:
    response = client.post('/predict', json=json.loads(sys.argv[2]))
    assert response.status_code == 200
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(model_path), json.dumps(GOOD)],
        cwd=Path(__file__).resolve().parents[1],
        check=True, capture_output=True, text=True, timeout=30,
    )
    entries = [json.loads(line) for line in result.stdout.splitlines()]
    predictions = [entry for entry in entries if entry["message"] == "prediction"]
    assert len(predictions) == 1
    prediction = predictions[0]
    assert prediction["prediction"] == pytest.approx(85.0)
    assert prediction["latency_ms"] >= 0
    assert set(prediction) == {"time", "level", "message", "prediction", "latency_ms"}
    assert "inputs" not in result.stdout


def test_log_line_is_one_json_object():
    record = logging.LogRecord("opd.api", logging.INFO, __file__, 1, "prediction", None, None)
    record.fields = {"prediction": 42.0, "latency_ms": 3.1}
    line = JsonFormatter().format(record)
    assert "\n" not in line
    parsed = json.loads(line)
    assert parsed["message"] == "prediction"
    assert parsed["prediction"] == 42.0


def test_logger_writes_to_a_stream_not_a_file():
    ours = [h for h in get_logger().handlers if isinstance(h.formatter, JsonFormatter)]
    assert len(ours) == 1
    assert not isinstance(ours[0], logging.FileHandler)
