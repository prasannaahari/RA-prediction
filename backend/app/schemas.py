
from typing import Literal

from pydantic import BaseModel, Field


class PatientInput(BaseModel):

    age: int = Field(ge=18, le=120)

    gender: Literal["Male", "Female"]

    esr: float | None = Field(default=None, ge=0)

    crp: float | None = Field(default=None, ge=0)

    rf: float | None = Field(default=None, ge=0)

    anti_ccp: float | None = Field(default=None, ge=0)


class PredictionResponse(BaseModel):

    predicted_class: Literal["RA", "Non-RA"]

    ra_probability: float

    non_ra_probability: float

    classification_threshold: float

    warning: str
