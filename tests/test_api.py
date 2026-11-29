import json
import logging

import pytest
from fastapi.testclient import TestClient

from app.jsonlog import JsonFormatter, get_logger
from app.main import app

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


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_is_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_returns_plausible_minutes(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    assert 0 < r.json()["prediction"] < 500


def test_more_patients_ahead_means_longer_wait(client):
    short = client.post("/predict", json={**GOOD, "patients_ahead": 2}).json()["prediction"]
    long = client.post("/predict", json={**GOOD, "patients_ahead": 70}).json()["prediction"]
    assert long > short


def test_client_rule_patients_ahead_over_150_is_rejected(client):
    assert client.post("/predict", json={**GOOD, "patients_ahead": 151}).status_code == 422


def test_client_rule_negative_lab_tests_is_rejected(client):
    assert client.post("/predict", json={**GOOD, "lab_tests_pending": -1}).status_code == 422


def test_rule_boundaries_are_still_accepted(client):
    r = client.post("/predict", json={**GOOD, "patients_ahead": 150, "lab_tests_pending": 0})
    assert r.status_code == 200


@pytest.mark.parametrize("field", list(GOOD))
def test_every_field_is_required(client, field):
    body = {k: v for k, v in GOOD.items() if k != field}
    assert client.post("/predict", json=body).status_code == 422


@pytest.mark.parametrize("field,value", [
    ("department", "Gen."),
    ("wing", "North Wing"),
    ("arrival_hour", 25),
])
def test_bad_values_are_rejected(client, field, value):
    assert client.post("/predict", json={**GOOD, field: value}).status_code == 422


def test_unknown_field_is_rejected(client):
    assert client.post("/predict", json={**GOOD, "wait_min": 30}).status_code == 422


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
