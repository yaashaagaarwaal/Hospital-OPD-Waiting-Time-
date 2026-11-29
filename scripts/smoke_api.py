"""Check a running local or containerized service using only the standard library."""

import argparse
import json
import math
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


# Synthetic inputs, independent of the private train/later CSV files.
SAMPLE = {
    "patients_ahead": 20,
    "doctors_on_duty": 3,
    "arrival_hour": 10,
    "avg_consult_min": 10.0,
    "lab_tests_pending": 5,
    "distance_km": 12.5,
    "department": "General",
    "wing": "Old Wing",
}


def request_json(url, payload=None):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=3) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.load(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--wait-seconds", type=float, default=30)
    options = parser.parse_args()
    base = options.url.rstrip("/")
    deadline = time.monotonic() + max(options.wait_seconds, 0)
    while True:
        try:
            status, health = request_json(base + "/health")
            if status == 200 and health.get("status") == "ok":
                break
        except OSError:  # refused, reset or dropped while the server starts
            pass
        if time.monotonic() >= deadline:
            raise SystemExit("Health check failed; inspect the service startup logs.")
        time.sleep(0.5)

    status, body = request_json(base + "/predict", SAMPLE)
    if status != 200 or set(body) != {"prediction"}:
        raise SystemExit("Valid prediction request failed.")
    prediction = body["prediction"]
    if type(prediction) not in (int, float) or not math.isfinite(prediction):
        raise SystemExit("Prediction must be a finite number of minutes.")

    for field, invalid in [("patients_ahead", 151), ("lab_tests_pending", -1)]:
        status, body = request_json(base + "/predict", {**SAMPLE, field: invalid})
        if status != 422:
            raise SystemExit(f"Client rule failed: {field} must be rejected with 422.")
    print("API smoke checks passed: health, champion inference, and both client rules.")


if __name__ == "__main__":
    main()
