# Hospital-OPD-Waiting-Time-

## Group G005

Problem: **MP069** --- OPD Waiting Time (Nagpur)

Faculty: Amit Soni   Batch: 3

Members:

- S24CSEU0259  Yatharth Sharma
- S24CSEU0249  Yash Agarwal
- S24CSEU0337  Mohd khan Saif
- S24CSEU0322  Riddhi Gandhi

## Part 3: FastAPI, tests, and Docker

The service uses the fitted champion pipeline at `models/model.joblib`.
The registered model in `mlflow.db` is `opd-wait-time`, with version 1
assigned the `champion` alias. Keep the exported artifact synchronized with
the champion if the model lead promotes a new version. Training and serving
must use the same pinned pandas, numpy, scikit-learn, and joblib versions.
Only load a trusted artifact produced by this project.

### Run the API

Use Python 3.12 to match the Docker image:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The pipeline loads once at startup. A missing, unreadable, or invalid model
stops startup with an explicit error. To use another trusted artifact, set
`MODEL_PATH` before launching Uvicorn; otherwise the default path is resolved
relative to the repository, independent of the current working directory.

`GET /health` returns `{"status":"ok"}` after successful startup. Interactive
API documentation is at `http://localhost:8000/docs`.

`POST /predict` takes exactly these eight fields and returns waiting minutes:

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"patients_ahead":20,"doctors_on_duty":3,"arrival_hour":10,"avg_consult_min":10,"lab_tests_pending":5,"distance_km":12.5,"department":"General","wing":"Old Wing"}'
```

The response is `{"prediction": <minutes>}`. The Pydantic schema rejects
`patients_ahead > 150` and `lab_tests_pending < 0` with HTTP 422 before model
inference. Missing or extra fields, unknown departments or wings, impossible
counts, and non-finite numeric inputs are also rejected. Inference failures
return HTTP 500 with `{"detail":"Prediction failed"}`. Successful predictions
emit one JSON line to stdout with the prediction and latency, without logging
request features or personal details.

### Run the tests

```bash
python -m pytest -q
```

API tests fit a small synthetic scikit-learn pipeline in a temporary directory.
They do not require the original CSVs, MLflow, or `models/model.joblib`. They
cover real serialized pipeline loading, request constraints, feature order,
startup failures, invalid model outputs, and JSON logging. Existing cleaning
tests continue to use small in-memory data.

### Build and verify Docker

Install and start a Docker engine first, then run from the repository root:

```bash
docker build -t mp069-api:1.0 .
docker run --rm --name mp069-api -p 8000:8000 mp069-api:1.0
```

The image uses `python:3.12-slim`, installs pinned dependencies before copying
application code, loads the committed champion artifact, runs as a non-root
user, and exposes port 8000. Its health check calls `/health`. The build
context excludes private datasets, local environments, credentials, and
tracking artifacts.

In a second terminal, verify the running container:

```bash
python scripts/smoke_api.py
docker inspect --format '{{.State.Health.Status}}' mp069-api
```

The smoke check waits for readiness, makes a prediction with synthetic inputs,
and checks that both client-rule violations return 422. It also works against
a local Uvicorn server or another forwarded port:

```bash
python scripts/smoke_api.py --url http://127.0.0.1:8080 --wait-seconds 60
```

Docker reports `starting` until its first health check succeeds. Model tests
and HTTP smoke checks can run locally without Docker; building and running
the image require a working Docker engine.

