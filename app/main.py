import os
import math
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from app.jsonlog import get_logger
from app.schemas import PredictRequest, PredictResponse

MODEL_PATH = Path(os.environ.get(
    "MODEL_PATH", Path(__file__).resolve().parent.parent / "models" / "model.joblib"
))
FEATURES = ["patients_ahead", "doctors_on_duty", "arrival_hour", "avg_consult_min",
            "lab_tests_pending", "distance_km", "department", "wing"]

def create_app(model_path: str | Path | None = None) -> FastAPI:
    """Load the champion once; allow tests to supply their own model file."""
    artifact = Path(model_path) if model_path is not None else MODEL_PATH

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if not artifact.is_file():
            raise RuntimeError(
                f"Champion model missing: {artifact}. Export the fitted pipeline "
                "to models/model.joblib or set MODEL_PATH before starting Uvicorn."
            )
        try:
            model = joblib.load(artifact)
        except Exception as error:
            raise RuntimeError(f"Unable to load champion model: {artifact}") from error
        if not callable(getattr(model, "predict", None)):
            raise RuntimeError("Champion model must expose predict(DataFrame).")
        application.state.model = model
        application.state.log = get_logger()
        application.state.log.info("model loaded")
        try:
            yield
        finally:
            del application.state.model

    application = FastAPI(title="MP069 OPD waiting time", lifespan=lifespan)

    @application.get("/health")
    def health():
        return {"status": "ok"}

    @application.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request):
        start = time.perf_counter()
        row = pd.DataFrame([body.model_dump()], columns=FEATURES)
        try:
            minutes = float(request.app.state.model.predict(row)[0])
            if not math.isfinite(minutes):
                raise ValueError("Non-finite prediction")
        except Exception as error:
            raise HTTPException(status_code=500, detail="Prediction failed") from error
        request.app.state.log.info("prediction", extra={"fields": {
            "prediction": minutes,
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        }})
        return {"prediction": minutes}

    return application


app = create_app()
