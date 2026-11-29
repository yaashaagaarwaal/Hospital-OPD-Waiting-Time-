from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

VALID_PAYLOAD = {
    "patients_ahead": 10,
    "doctors_on_duty": 3,
    "arrival_hour": 10,
    "avg_consult_min": 12.0,
    "lab_tests_pending": 2,
    "distance_km": 5.0,
    "department": "General",
    "wing": "Old Wing",
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_a_number():
    r = client.post("/predict", json=VALID_PAYLOAD)
    assert r.status_code == 200
    assert isinstance(r.json()["wait_min"], float)


def test_predict_rejects_too_many_patients_ahead():
    bad = {**VALID_PAYLOAD, "patients_ahead": 151}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_rejects_negative_lab_tests_pending():
    bad = {**VALID_PAYLOAD, "lab_tests_pending": -1}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422
