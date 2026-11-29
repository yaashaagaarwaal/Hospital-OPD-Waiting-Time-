# Hospital-OPD-Waiting-Time-

## Group G005

Problem: **MP069** --- OPD Waiting Time (Nagpur)

Faculty: Amit Soni   Batch: 3

Members:

- S24CSEU0259  Yatharth Sharma
- S24CSEU0249  Yash Agarwal
- S24CSEU0337  Mohd khan Saif
- S24CSEU0322  Riddhi Gandhi

## Part 3: service lead

The service lead owns the FastAPI service, request validation, API tests, and
Docker image definition (handbook section 4). The API also writes structured
prediction logs. GitHub Actions and Kubernetes are the Ops lead's work.

### Prerequisites and model handoff

The data-cleaning code and DVC pointers are present. The original local train
and later files match their DVC hashes. At the start of Part 3, no branch or
open PR contained Part 2's training code, `mlflow.db`, or `models/model.joblib`.
The model lead must supply the real champion before serving real predictions
or building the production image.

Export a fitted scikit-learn pipeline, including its preprocessing, to
`models/model.joblib`. Its `predict` method must accept a pandas DataFrame
with these eight columns in order:

```text
patients_ahead, doctors_on_duty, arrival_hour, avg_consult_min,
lab_tests_pending, distance_km, department, wing
```

The output must be predicted waiting minutes. Exclude `record_id`, `date`,
`wait_min`, and the leaking `token_called_after_min` column. Use the same
scikit-learn, numpy, pandas, and joblib versions for training and serving;
coordinate any version changes with the model lead. Only load a trusted
artifact produced by this project. The service fails startup with an explicit
message if the artifact is absent; it never substitutes a test model.

### Run and test

Use Python 3.12, matching Docker:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
# After the real champion has been exported:
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Tests train a tiny synthetic pipeline inside pytest's temporary directory.
They require neither the original CSVs nor a committed champion artifact.

`GET /health` returns `{"status":"ok"}` once startup has loaded the model.
`POST /predict` returns `{"prediction": <minutes>}`:

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"patients_ahead":20,"doctors_on_duty":2,"arrival_hour":10,"avg_consult_min":8,"lab_tests_pending":2,"distance_km":5,"department":"General","wing":"Old Wing"}'
```

The schema requires exactly the eight documented fields. In particular,
`patients_ahead > 150` and `lab_tests_pending < 0` return 422 before calling
the model. The API also rejects missing or extra fields, invalid departments
or wings, and impossible numeric inputs. Successful predictions emit one JSON
line to stdout containing the timestamp, level, event, prediction, and latency.
Request features and personal details are not logged.

### Docker

Once `models/model.joblib` exists, with Docker installed and running:

```bash
docker build -t mp069-api:1.0 .
docker run --rm -p 8000:8000 mp069-api:1.0
```

The Dockerfile installs pinned dependencies before copying application code,
exposes port 8000, and starts Uvicorn on `0.0.0.0:8000`. The `.dockerignore`
excludes datasets, Git metadata, secrets, tests, and local environments.

After starting the container, check `http://localhost:8000/health` and use the
prediction request above. The model artifact and a running Docker engine are
required for this check. The Ops lead can use the same `python -m pytest -q`
command in CI and deploy image `mp069-api:1.0` with the assignment's Kubernetes
settings.

