"""FastAPI prediction service for MP015 Pharmacy Daily Sales."""

from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any

import joblib
import pandas as pd
import yaml
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

PARAMS_PATH = Path("params.yaml")


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON for stdout."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        return json.dumps(payload)


def setup_logger() -> logging.Logger:
    """Configure stdout-only JSON logger."""
    logger = logging.getLogger("pharmacy_sales.api")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    return logger


logger = setup_logger()


def load_model_path(params_path: Path = PARAMS_PATH) -> Path:
    """Read champion model path from params.yaml."""
    if params_path.exists():
        with open(params_path, "r", encoding="utf-8") as f:
            params = yaml.safe_load(f) or {}
        configured = params.get("output", {}).get("model_path")
        if configured:
            return Path(configured)
    return Path("models/model.joblib")


def get_model(application: FastAPI) -> Any:
    """Return cached model or load it on first use."""
    model = getattr(application.state, "model", None)
    if model is None:
        model = joblib.load(load_model_path())
        application.state.model = model
    return model


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Preload the champion model at service startup."""
    model_path = load_model_path()
    if model_path.exists():
        application.state.model = joblib.load(model_path)
    yield


app = FastAPI(
    title="MP015 Pharmacy Daily Sales API",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    """Validated request body enforcing the client's two business rules."""

    model_config = ConfigDict(extra="forbid")

    flu_cases_reported: int
    temp_c: float = Field(..., ge=2.5, description="Minimum temperature must be >= 2.5 C")
    nearby_clinics: int
    discount_pct: float
    stock_lines: int = Field(..., le=5000, description="Stock lines cannot exceed 5000")
    distance_to_hospital_km: float
    shop_type: str
    locality: str


class PredictResponse(BaseModel):
    """Prediction response payload."""

    prediction: float


@app.get("/health")
def health() -> dict[str, str]:
    """Readiness and liveness health check."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Predict daily medicine units sold and emit a JSON log line."""
    start = time.perf_counter()
    model = get_model(app)
    features_df = pd.DataFrame([request.model_dump()])
    pred = float(model.predict(features_df)[0])
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    logger.info(
        "prediction_served",
        extra={
            "extra_fields": {
                "event": "prediction",
                "shop_type": request.shop_type,
                "locality": request.locality,
                "prediction": round(pred, 4),
                "latency_ms": latency_ms,
            }
        },
    )
    return PredictResponse(prediction=round(pred, 4))
