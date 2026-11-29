# Hospital OPD Waiting Time (MP069)

SCSE3040 MLOps mini project. We predict `wait_min`, the minutes a patient
waits from taking a token to entering the doctor's room, for the OPD at
Nagpur District Hospital. It is a regression problem, measured with MAE.

## Group G005

Problem: **MP069**, OPD Waiting Time (Nagpur)
Faculty: Amit Soni, Batch 3

| Enrolment no. | Name |
|---|---|
| S24CSEU0259 | Yatharth Sharma |
| S24CSEU0249 | Yash Agarwal |
| S24CSEU0337 | Mohd Khan Saif |
| S24CSEU0322 | Riddhi Gandhi |

## Repository layout

```
params.yaml                  all paths and settings, read by every script
src/opd/checks.py            stage 1: the seven data-problem checks
src/opd/run_checks.py        stage 1: runs the checks on train.csv
src/opd/clean.py             stage 2: cleaning shared by train, later, holdout
src/opd/prepare.py           stage 2: writes the cleaned train file
src/opd/train.py             stage 2: trains v1 with MLflow tracking
src/opd/monitor.py           stage 4: PSI, MAE per group, promotion rule
src/opd/retrain.py           stage 4: drift report, v2 retrain, promotion
src/opd/predict.py           stage 4: holdout predictions with the champion
app/                         stage 3: FastAPI service and JSON logging
tests/                       pytest suite (no CSVs needed)
scripts/smoke_api.py         HTTP checks against a running service
data/raw/*.csv.dvc           DVC pointers for train.csv and later.csv
mlflow.db                    MLflow runs and model registry
models/model.joblib          champion pipeline served by the API
Dockerfile, .dockerignore    container image
.github/workflows/ci.yml     CI: pytest on every push
k8s/                         Kubernetes Deployment and Service
reports/findings.yaml        the filled-in findings form
reports/monitoring.json      full stage 4 output
predictions/holdout_predictions.csv
```

## Setup

Python 3.11 or 3.12. Every library in `requirements.txt` is pinned.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
dvc pull                           # or copy train.csv and later.csv into data/raw/
```

The `opd` scripts are run as modules with `src` on the path:

```bash
export PYTHONPATH=src              # PowerShell: $env:PYTHONPATH = "src"
```

## Stage 1: data version control and data problems

`train.csv` and `later.csv` are tracked with DVC (`data/raw/*.csv.dvc`), so the
CSVs themselves are not in git. `holdout_features.csv` is committed.

```bash
python -m opd.run_checks
```

Results for `train.csv` (1000 rows as given):

| Problem | Present | Details |
|---|---|---|
| Leaking column | yes | `token_called_after_min`: filled in after the visit and missing from the holdout file |
| Unit mix-up | no | min, mean and max of every numeric column match across the three wings |
| Sentinel value | yes | `lab_tests_pending = -1`, 41 rows |
| Duplicate rows | no | 0, with or without `record_id` |
| Stuck sensor | no | the longest run of a repeated value is 4 rows |
| Target typos | yes | 14 rows with `wait_min` from 650 to 1740 (real values stop at 197) |
| Spelling variants | yes | `department` has 15 spellings of 3 real levels |

## Stage 2: cleaning, tracking and registry

`src/opd/clean.py` drops the leaking column, maps the department spellings to
General, Paediatrics and Orthopaedics, and replaces the `-1` sentinel with the
train median. For train only, it also removes the 14 rows with a mistyped
target, leaving 986 rows.

```bash
python -m opd.prepare        # writes data/processed/train_clean.csv
python -m opd.train          # 3 MLflow runs, registers the best as version 1
```

The model is a scikit-learn pipeline: one-hot encoding for `department` and
`wing`, then a random forest. Three settings from `params.yaml` were tried on
an 80/20 split (validation MAE 7.65 to 10.03 minutes). The best run uses 200
trees with no depth limit.

- Tracking: `sqlite:///mlflow.db`, experiment `opd-wait-time`
- Every run logs `data_sha256` (SHA-256 of the original `train.csv`) and `mae_val`
- Registered model `opd-wait-time`, version 1 = v1 (run `bf91ea1c51bb408d887b7e23689dea2c`)

Model files go to `mlruns/` (gitignored); only `mlflow.db` is committed.
View the runs with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Stage 3: API, Docker, CI, Kubernetes, logging

### API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- `GET /health` returns `{"status": "ok"}`.
- `POST /predict` takes exactly `patients_ahead`, `doctors_on_duty`,
  `arrival_hour`, `avg_consult_min`, `lab_tests_pending`, `distance_km`,
  `department`, `wing`, and returns `{"prediction": <minutes>}`.

```bash
curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"patients_ahead":20,"doctors_on_duty":3,"arrival_hour":10,"avg_consult_min":10,"lab_tests_pending":5,"distance_km":12.5,"department":"General","wing":"Old Wing"}'
```

The client's two rules are in the pydantic schema (`app/schemas.py`), so a bad
request gets 422 before it reaches the model:

1. `patients_ahead` above 150 is rejected (`Field(..., le=150)`).
2. `lab_tests_pending` below 0 is rejected (`Field(..., ge=0)`).

Missing or extra fields, unknown departments or wings, and NaN or infinite
numbers are rejected too. The model loads once at startup from
`models/model.joblib` (override with `MODEL_PATH`); if it is missing or
broken, the service refuses to start.

### Logging

`app/jsonlog.py` formats logs as JSON and writes them to stdout. Each
prediction produces one line with the prediction and latency only, never the
request fields:

```json
{"time": "2026-11-29T14:35:17+00:00", "level": "INFO", "message": "prediction", "prediction": 119.825, "latency_ms": 12.21}
```

### Tests

```bash
python -m pytest -q
```

52 tests, including `TestClient` tests of both endpoints and both client
rules. They build small data and a throwaway model inside the tests, so they
need neither the CSVs nor `mlflow.db`.

### Docker

```bash
docker build -t mp069-api:1.0 .
docker run --rm --name mp069-api -p 8000:8000 mp069-api:1.0
python scripts/smoke_api.py        # in a second terminal
```

The image is based on `python:3.12-slim`. It installs requirements before
copying the code, runs as a non-root user, exposes port 8000 and has a
health check on `/health`. `.dockerignore` keeps data, tests, `mlflow.db` and
secrets out of the build context. The smoke script waits for the service,
makes a prediction and checks that both rules return 422.

### CI

`.github/workflows/ci.yml` runs on every push and pull request. It installs
`requirements.txt` on Python 3.12 and runs `pytest`.

### Kubernetes

| | |
|---|---|
| Deployment | `mp069-api`, 2 replicas, image `mp069-api:1.0`, container port 8000 |
| Service | `mp069-svc`, port 80 → 8000, selector `app: mp069-api` |
| Probes | readiness (after 5 s) and liveness (after 20 s), both on `/health` |

```bash
kubectl apply -f k8s/
kubectl port-forward svc/mp069-svc 8080:80
python scripts/smoke_api.py --url http://127.0.0.1:8080
```

## Stage 4: drift, retraining, holdout predictions

```bash
python -m opd.retrain        # PSI, v1 MAE per wing, v2, promotion rule
python -m opd.predict        # writes predictions/holdout_predictions.csv
```

`opd.retrain` rebuilds v1 exactly as `opd.train` did (same split and seed,
identical predictions to the registered version 1). It then:

1. Computes PSI for every numeric column, cleaned train vs `later.csv`, using
   10 bins at the deciles of train.
2. Measures v1's MAE on `later.csv` for each wing.
3. Sorts `later.csv` by date and trains v2 (same settings as v1) on cleaned
   train plus the first 70%. Both models are compared on the last 30%.
4. Applies the client's rule: promote v2 only if its MAE is at least 15% lower.

v2 is logged to MLflow with `data_sha256` and its metrics and is registered as
version 2. Running `opd.retrain` again would register another version.

| Result | Value |
|---|---|
| PSI | patients_ahead 3.4576, lab_tests_pending 0.0731, avg_consult_min 0.0302, doctors_on_duty 0.0229, distance_km 0.0130, arrival_hour 0.0080 |
| Most drifted feature | `patients_ahead` |
| v1 MAE on later.csv | Old Wing 18.78, New Wing 58.86, Annexe 12.56 |
| Worst served group | New Wing |
| MAE on last 30% (90 rows from 2026-08-13) | v1 37.74, v2 17.33 |
| Decision | **promote**: v2 is 54% better (17.33 ≤ 0.85 × 37.74) |

What changed: queues got much longer (mean `patients_ahead` went from 40 to
74, with values up to 117, past train's maximum of 80), and a random forest
cannot predict beyond what it saw in training. New Wing also slowed down: each
extra patient now adds about 1.8 minutes of waiting instead of about 0.8.

v2 is now `@champion` (version 2) and is exported to `models/model.joblib`,
so the API and Docker image serve it. `opd.predict` uses it to score all 250
rows of `holdout_features.csv` into `predictions/holdout_predictions.csv`
(`record_id,prediction`).

All results are recorded in `reports/findings.yaml`, with the full output in
`reports/monitoring.json`.
