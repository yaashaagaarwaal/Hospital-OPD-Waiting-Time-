from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.joblib"
FEATURES = ["patients_ahead", "doctors_on_duty", "arrival_hour",
            "avg_consult_min", "lab_tests_pending", "distance_km",
            "department", "wing"]

app = FastAPI(title="MP069 OPD wait-time predictor")
model = joblib.load(MODEL_PATH)


class PredictRequest(BaseModel):
    patients_ahead: int = Field(..., ge=0, le=150)
    doctors_on_duty: int
    arrival_hour: int
    avg_consult_min: float
    lab_tests_pending: int = Field(..., ge=0)
    distance_km: float
    department: str
    wing: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    row = pd.DataFrame([req.model_dump()])[FEATURES]
    wait_min = float(model.predict(row)[0])
    return {"wait_min": wait_min}
