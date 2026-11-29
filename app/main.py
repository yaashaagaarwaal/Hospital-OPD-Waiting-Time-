"""Serve the champion pipeline exported by the Part 2 model lead."""

from contextlib import asynccontextmanager
import math
from pathlib import Path
from time import perf_counter
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.prediction_logging import prediction_logger


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.joblib"
FEATURES = (
    "patients_ahead", "doctors_on_duty", "arrival_hour", "avg_consult_min",
    "lab_tests_pending", "distance_km", "department", "wing",
)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    patients_ahead: int = Field(..., ge=0, le=150)
    doctors_on_duty: int = Field(..., gt=0)
    arrival_hour: int = Field(..., ge=0, le=23)
    avg_consult_min: float = Field(..., gt=0)
    lab_tests_pending: int = Field(..., ge=0)
    distance_km: float = Field(..., ge=0)
    department: Literal["General", "Paediatrics", "Orthopaedics"]
    wing: Literal["Old Wing", "New Wing", "Annexe"]


class PredictionResponse(BaseModel):
    prediction: float = Field(..., allow_inf_nan=False)


def create_app(model_path: str | Path = MODEL_PATH) -> FastAPI:
    """Load one trusted champion artifact at startup, including in each worker."""
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        artifact = Path(model_path)
        if not artifact.is_file():
            raise RuntimeError(
                f"Champion model missing: {artifact}. Complete Part 2 and export "
                "the fitted preprocessing and regression pipeline to models/model.joblib."
            )
        model = joblib.load(artifact)
        if not callable(getattr(model, "predict", None)):
            raise RuntimeError("The champion artifact must expose predict(DataFrame).")
        application.state.model = model
        application.state.prediction_logger = prediction_logger()
        try:
            yield
        finally:
            del application.state.model

    application = FastAPI(title="MP069 OPD waiting time", lifespan=lifespan)

    @application.get("/health")
    def health():
        return {"status": "ok"}

    @application.post("/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest, request: Request):
        started = perf_counter()
        features = pd.DataFrame([payload.model_dump()], columns=FEATURES)
        try:
            prediction = float(request.app.state.model.predict(features)[0])
            if not math.isfinite(prediction):
                raise ValueError("Non-finite prediction")
        except Exception as error:
            raise HTTPException(status_code=500, detail="Prediction failed") from error
        request.app.state.prediction_logger.info(
            "prediction",
            extra={
                "prediction": prediction,
                "latency_ms": round((perf_counter() - started) * 1000, 3),
            },
        )
        return {"prediction": prediction}

    return application


app = create_app()
