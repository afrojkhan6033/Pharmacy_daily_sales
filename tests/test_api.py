"""Pytest test suite for MP015 Pharmacy Daily Sales API.

Tests run without the raw CSVs (CI does not have them).
Small synthetic DataFrames are built inline.
Minimum 3 tests including at least one TestClient test (handbook section 9).
"""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app, PredictRequest


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

VALID_PAYLOAD = {
    "flu_cases_reported": 100,
    "temp_c": 25.0,
    "nearby_clinics": 5,
    "discount_pct": 10.0,
    "stock_lines": 1500,
    "distance_to_hospital_km": 3.5,
    "shop_type": "chain",
    "locality": "Old Town",
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Test 1: /health endpoint returns {"status": "ok"}
# ---------------------------------------------------------------------------

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


# ---------------------------------------------------------------------------
# Test 2: /predict returns a valid numeric prediction for a good request
# ---------------------------------------------------------------------------

def test_predict_valid(client):
    r = client.post("/predict", json=VALID_PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert "prediction" in body
    assert isinstance(body["prediction"], float)
    assert 0 < body["prediction"] < 100_000


# ---------------------------------------------------------------------------
# Test 3: stock_lines > 5000 is rejected with 422 (client rule 1)
# ---------------------------------------------------------------------------

def test_predict_stock_lines_too_high(client):
    bad = {**VALID_PAYLOAD, "stock_lines": 5001}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# Test 4: temp_c < 2.5 is rejected with 422 (client rule 2)
# ---------------------------------------------------------------------------

def test_predict_temp_too_low(client):
    bad = {**VALID_PAYLOAD, "temp_c": 2.4}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# Test 5: boundary values (stock_lines == 5000 and temp_c == 2.5) are accepted
# ---------------------------------------------------------------------------

def test_predict_boundary_values_accepted(client):
    boundary = {**VALID_PAYLOAD, "stock_lines": 5000, "temp_c": 2.5}
    r = client.post("/predict", json=boundary)
    assert r.status_code == 200


# ---------------------------------------------------------------------------
# Test 6: schema rejects extra fields (extra="forbid")
# ---------------------------------------------------------------------------

def test_predict_extra_field_rejected(client):
    bad = {**VALID_PAYLOAD, "unknown_field": 999}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# Test 7: PredictRequest schema has exactly the 8 required fields
# ---------------------------------------------------------------------------

def test_schema_has_correct_fields():
    expected = {
        "flu_cases_reported", "temp_c", "nearby_clinics", "discount_pct",
        "stock_lines", "distance_to_hospital_km", "shop_type", "locality",
    }
    assert set(PredictRequest.model_fields.keys()) == expected


# ---------------------------------------------------------------------------
# Test 8: cleaning utilities work on a small synthetic DataFrame (no CSVs)
# ---------------------------------------------------------------------------

def test_clean_dataset_synthetic():
    from src.pharmacy_sales.clean import clean_dataset

    raw = pd.DataFrame([
        {"record_id": "R1", "date": "2026-01-01", "flu_cases_reported": 50,
         "temp_c": 25.0, "nearby_clinics": 3, "discount_pct": 9999.0,
         "stock_lines": 1000, "distance_to_hospital_km": 2.0,
         "shop_type": "CHAIN", "locality": "Old Town", "units_sold": 300},
        {"record_id": "R1", "date": "2026-01-01", "flu_cases_reported": 50,
         "temp_c": 25.0, "nearby_clinics": 3, "discount_pct": 9999.0,
         "stock_lines": 1000, "distance_to_hospital_km": 2.0,
         "shop_type": "CHAIN", "locality": "Old Town", "units_sold": 300},
        {"record_id": "R2", "date": "2026-01-02", "flu_cases_reported": 80,
         "temp_c": 30.0, "nearby_clinics": 5, "discount_pct": 12.0,
         "stock_lines": 1500, "distance_to_hospital_km": 4.0,
         "shop_type": "ind.", "locality": "New Town", "units_sold": 350},
    ])
    cleaned = clean_dataset(raw, is_training=False)
    assert cleaned.duplicated().sum() == 0
    assert (cleaned["discount_pct"] == 9999).sum() == 0
    assert set(cleaned["shop_type"].unique()).issubset({"chain", "hospital_store", "independent"})
