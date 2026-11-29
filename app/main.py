import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI

from app.jsonlog import get_logger
from app.schemas import PredictRequest, PredictResponse

MODEL_PATH = Path(os.environ.get(
    "MODEL_PATH", Path(__file__).resolve().parent.parent / "models" / "model.joblib"
))
FEATURES = ["patients_ahead", "doctors_on_duty", "arrival_hour", "avg_consult_min",
            "lab_tests_pending", "distance_km", "department", "wing"]

log = get_logger()


@asynccontextmanager
async def lifespan(app):
    app.state.model = joblib.load(MODEL_PATH)
    log.info("model loaded", extra={"fields": {"path": str(MODEL_PATH)}})
    yield


app = FastAPI(title="MP069 OPD waiting time", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest):
    start = time.perf_counter()
    row = pd.DataFrame([body.model_dump()])[FEATURES]
    minutes = float(app.state.model.predict(row)[0])
    log.info("prediction", extra={"fields": {
        "inputs": body.model_dump(),
        "prediction": round(minutes, 2),
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
    }})
    return {"prediction": minutes}
