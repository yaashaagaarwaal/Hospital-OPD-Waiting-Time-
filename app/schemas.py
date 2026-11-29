from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    # Client rule 1: more than 150 patients ahead is impossible.
    patients_ahead: int = Field(..., ge=0, le=150)
    doctors_on_duty: int = Field(..., ge=1)
    arrival_hour: int = Field(..., ge=0, le=23)
    avg_consult_min: float = Field(..., gt=0)
    # Client rule 2: a negative count is always a typing mistake.
    lab_tests_pending: int = Field(..., ge=0)
    distance_km: float = Field(..., ge=0)
    department: Literal["General", "Paediatrics", "Orthopaedics"]
    wing: Literal["Old Wing", "New Wing", "Annexe"]


class PredictResponse(BaseModel):
    prediction: float = Field(..., allow_inf_nan=False)
