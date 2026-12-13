
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


# Add the backend directory to Python's import path.
BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.main import app


client = TestClient(app)


# A standard valid patient for testing.
VALID_PATIENT = {
    "age": 50,
    "gender": "Female",
    "esr": 24.0,
    "crp": 13.0,
    "rf": 20.0,
    "anti_ccp": 20.0,
}


def test_root_endpoint():
    """Check whether the API root endpoint is working."""

    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["message"] == "RA Prediction API is running"
    assert data["status"] == "active"


def test_valid_patient_prediction():
    """Check whether valid patient data produces a prediction."""

    response = client.post("/predict", json=VALID_PATIENT)

    assert response.status_code == 200

    data = response.json()

    assert data["predicted_class"] in ["RA", "Non-RA"]
    assert 0 <= data["ra_probability"] <= 1
    assert 0 <= data["non_ra_probability"] <= 1

    assert data["ra_probability"] + data["non_ra_probability"] == pytest.approx(
        1.0, abs=0.0002
    )

    assert data["classification_threshold"] == 0.5
    assert "Research prototype only" in data["warning"]


def test_prediction_with_missing_biomarkers():
    """Check whether the model handles missing biomarker values."""

    patient = {
        "age": 50,
        "gender": "Female",
        "esr": None,
        "crp": None,
        "rf": None,
        "anti_ccp": None,
    }

    response = client.post("/predict", json=patient)

    assert response.status_code == 200

    data = response.json()

    assert data["predicted_class"] in ["RA", "Non-RA"]


def test_prediction_with_omitted_biomarkers():
    """Check whether omitted optional fields are accepted."""

    patient = {
        "age": 50,
        "gender": "Male",
    }

    response = client.post("/predict", json=patient)

    assert response.status_code == 200


@pytest.mark.parametrize("invalid_age", [17, 121, 0, -5])
def test_invalid_age(invalid_age):
    """Age outside the permitted range must be rejected."""

    patient = VALID_PATIENT.copy()
    patient["age"] = invalid_age

    response = client.post("/predict", json=patient)

    assert response.status_code == 422


@pytest.mark.parametrize("invalid_value", [-1, -10, -100])
def test_negative_biomarker_value(invalid_value):
    """Negative biomarker values must be rejected."""

    patient = VALID_PATIENT.copy()
    patient["esr"] = invalid_value

    response = client.post("/predict", json=patient)

    assert response.status_code == 422


def test_invalid_gender():
    """Gender must be Male or Female."""

    patient = VALID_PATIENT.copy()
    patient["gender"] = "Unknown"

    response = client.post("/predict", json=patient)

    assert response.status_code == 422


def test_missing_required_age():
    """Age is required and cannot be omitted."""

    patient = VALID_PATIENT.copy()
    del patient["age"]

    response = client.post("/predict", json=patient)

    assert response.status_code == 422


def test_missing_required_gender():
    """Gender is required and cannot be omitted."""

    patient = VALID_PATIENT.copy()
    del patient["gender"]

    response = client.post("/predict", json=patient)

    assert response.status_code == 422



def test_health_endpoint():
    """Check whether the API health endpoint works."""

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "healthy",
        "model_loaded": True
    }
