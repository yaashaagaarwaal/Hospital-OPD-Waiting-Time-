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
The registered model in `mlflow.db` is `opd-wait-time`. Version 1 is v1
(trained on cleaned `train.csv`); version 2 is the retrained v2, which now
holds the `champion` alias (see Part 4). `models/model.joblib` is the v2
pipeline. Training and serving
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


### CI

`.github/workflows/ci.yml` runs on every push and pull request: it installs
`requirements.txt` on Python 3.12 and runs `pytest`. The tests build their own
small data, so CI does not need the DVC-tracked CSVs.

### Kubernetes

`k8s/deployment.yaml` runs 2 replicas of `mp069-api:1.0` (Deployment
`mp069-api`, container port 8000). Readiness and liveness probes both hit
`/health`; liveness starts later (20 s vs 5 s) so a slow model load is not
killed. `k8s/service.yaml` exposes Service `mp069-svc` on port 80, forwarding
to 8000, selecting the same `app: mp069-api` label.

```bash
docker build -t mp069-api:1.0 .
kubectl apply -f k8s/
kubectl port-forward svc/mp069-svc 8080:80
python scripts/smoke_api.py --url http://127.0.0.1:8080
```

## Part 4: drift, retraining, holdout predictions

Get the data with `dvc pull` (or copy `train.csv` and `later.csv` from the zip
into `data/raw/`), then from the repository root with `PYTHONPATH=src`:

```bash
python -m opd.retrain   # PSI, v1 MAE per wing, v2 retrain, promotion rule
python -m opd.predict   # champion -> predictions/holdout_predictions.csv
```

`opd.retrain` rebuilds v1 exactly as `opd.train` did (same split and seed;
its predictions match the registered v1), computes PSI with 10 decile bins of
cleaned train, sorts `later.csv` by date, trains v2 with the same settings on
cleaned train plus the first 70%, and compares both on the last 30%. The v2
run is logged to MLflow with `data_sha256` and registered as version 2. The
full result is written to `reports/monitoring.json`.

| Result | Value |
|---|---|
| Most drifted feature | `patients_ahead` (PSI 3.46; every other column < 0.08) |
| v1 MAE on later.csv by wing | Old Wing 18.78, New Wing 58.86, Annexe 12.56 |
| Worst served group | New Wing |
| v1 / v2 MAE on last 30% (90 rows from 2026-08-13) | 37.74 / 17.33 |
| Decision | **promote** (54% lower; the rule needs at least 15%) |

Queues in later.csv are much longer (mean `patients_ahead` 40 -> 74, with
values up to 117, beyond train's maximum of 80). New Wing also changed: each
extra patient now adds about 1.8 minutes of waiting instead of about 0.8. v2
learns from the newer data, so it became `@champion` and was exported to
`models/model.joblib`.

Experiment `opd-wait-time` stores model files under the repo-relative
`mlruns/1` (gitignored); only `mlflow.db` is committed.
