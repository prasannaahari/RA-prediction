
from pathlib import Path
import json
import os

import joblib
import pandas as pd

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .schemas import PatientInput, PredictionResponse


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "ra_ann_pipeline.joblib"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "models"
    / "model_metadata.json"
)


# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}. "
        "Train the ANN before starting the API."
    )

if not METADATA_PATH.exists():
    raise FileNotFoundError(
        f"Model metadata not found: {METADATA_PATH}"
    )

model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

THRESHOLD = float(
    metadata.get("classification_threshold", 0.50)
)


# --------------------------------------------------
# 3. INITIALIZE FASTAPI
# --------------------------------------------------

app = FastAPI(
    title="RA Prediction API",
    description=(
        "Educational ANN-based rheumatoid arthritis "
        "classification research prototype."
    ),
    version="1.0.0"
)


# --------------------------------------------------
# 4. CORS CONFIGURATION
# --------------------------------------------------

app.add_middleware(
# --------------------------------------------------
# 4. CORS CONFIGURATION
# --------------------------------------------------

FRONTEND_ORIGIN = os.getenv("FRONTEND_ORIGIN")

ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173"
]

if FRONTEND_ORIGIN:
    ALLOWED_ORIGINS.append(FRONTEND_ORIGIN.rstrip("/"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# --------------------------------------------------
# 5. HOME ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "RA Prediction API is running",
        "model": "Artificial Neural Network",
        "architecture": "6-9-4-1",
        "status": "active"
    }


# --------------------------------------------------
# 6. HEALTH CHECK ENDPOINT
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model_loaded": True
    }


# --------------------------------------------------
# 7. PREDICTION ENDPOINT
# --------------------------------------------------

@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(patient: PatientInput):

    # Convert incoming patient details
    # into the exact feature order used during training.

    patient_data = pd.DataFrame([{

        "Age": patient.age,

        "Gender": (
            0 if patient.gender == "Female" else 1
        ),

        "ESR": patient.esr,

        "CRP": patient.crp,

        "RF": patient.rf,

        "Anti-CCP": patient.anti_ccp

    }])

    # Obtain model probability estimates
    probabilities = model.predict_proba(patient_data)[0]

    # Identify class probabilities safely
    probability_by_class = {
        int(label): float(probability)
        for label, probability in zip(
            model.classes_,
            probabilities
        )
    }

    ra_probability = probability_by_class[1]
    non_ra_probability = probability_by_class[0]

    # Apply the saved classification threshold
    predicted_class = (
        "RA"
        if ra_probability >= THRESHOLD
        else "Non-RA"
    )

    return PredictionResponse(

        predicted_class=predicted_class,

        ra_probability=round(ra_probability, 4),

        non_ra_probability=round(non_ra_probability, 4),

        classification_threshold=THRESHOLD,

        warning=(
            "Research prototype only. This prediction is not "
            "a medical diagnosis or a clinically validated "
            "risk estimate. Consult a qualified clinician."
        )
    )
