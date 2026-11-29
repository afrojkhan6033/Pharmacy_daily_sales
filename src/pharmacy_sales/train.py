"""Model training, MLflow experiment tracking, and champion registration."""

from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from .clean import compute_file_sha256, load_and_clean_train
    from .data_checks import FEATURE_COLS, NUMERIC_FEATURE_COLS, load_params
except ImportError:
    from clean import compute_file_sha256, load_and_clean_train
    from data_checks import FEATURE_COLS, NUMERIC_FEATURE_COLS, load_params

CATEGORICAL_COLS = ["shop_type", "locality"]
TARGET_COL = "units_sold"

MODEL_CLASSES = {
    "Ridge": Ridge,
    "RandomForestRegressor": RandomForestRegressor,
    "GradientBoostingRegressor": GradientBoostingRegressor,
}


def build_pipeline(model_type: str, model_params: dict[str, Any]) -> Pipeline:
    """Build a preprocessing + regressor pipeline for the 8 API features."""
    if model_type not in MODEL_CLASSES:
        raise ValueError(f"Unsupported model type: {model_type}")

    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURE_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )
    regressor = MODEL_CLASSES[model_type](**model_params)
    return Pipeline([("preprocessor", preprocessor), ("regressor", regressor)])


def train_and_track(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Train candidate models, track with MLflow, and register v1 @champion."""
    params = load_params(params_path)
    train_path = params["data"]["train_path"]
    data_sha256 = compute_file_sha256(train_path)
    clean_df = load_and_clean_train(params_path)

    X = clean_df[FEATURE_COLS]
    y = clean_df[TARGET_COL]

    mlflow_cfg = params["mlflow"]
    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    cv_folds = int(params["model"].get("cv_folds", 5))
    random_state = int(params["model"].get("random_state", 42))
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    best_result: dict[str, Any] | None = None

    for idx, cand in enumerate(params["model"]["candidates"], start=1):
        model_type = cand["type"]
        model_params = dict(cand.get("params", {}))
        pipe = build_pipeline(model_type, model_params)

        cv_scores = cross_val_score(
            pipe, X, y, cv=cv, scoring="neg_mean_absolute_error"
        )
        cv_mae = float(-np.mean(cv_scores))

        pipe.fit(X, y)
        train_mae = float(mean_absolute_error(y, pipe.predict(X)))

        run_name = f"v1_cand_{idx}_{model_type}"
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_param("data_sha256", data_sha256)
            mlflow.log_param("model_type", model_type)
            mlflow.log_param("model_stage", "v1")
            for k, v in model_params.items():
                mlflow.log_param(k, v)

            mlflow.log_metric("cv_mae", round(cv_mae, 4))
            mlflow.log_metric("train_mae", round(train_mae, 4))

            mlflow.sklearn.log_model(
                pipe,
                name="model",
                serialization_format="cloudpickle",
            )
            run_id = run.info.run_id

        print(
            f"[{idx}] {model_type} {model_params} -> "
            f"cv_mae={cv_mae:.4f}, train_mae={train_mae:.4f}, run_id={run_id}"
        )

        if best_result is None or cv_mae < best_result["cv_mae"]:
            best_result = {
                "run_id": run_id,
                "cv_mae": cv_mae,
                "model_type": model_type,
                "pipeline": pipe,
            }

    assert best_result is not None
    reg_name = mlflow_cfg["registered_model_name"]
    mv = mlflow.register_model(
        f"runs:/{best_result['run_id']}/model",
        reg_name,
    )
    client = MlflowClient()
    client.set_registered_model_alias(reg_name, "champion", mv.version)

    model_out = Path(params["output"]["model_path"])
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_result["pipeline"], model_out)

    summary = {
        "experiment_name": mlflow_cfg["experiment_name"],
        "best_run_id": best_result["run_id"],
        "registered_model_name": reg_name,
        "champion_version": int(mv.version),
        "best_cv_mae": round(best_result["cv_mae"], 4),
        "best_model_type": best_result["model_type"],
        "model_path": str(model_out),
    }
    print("\nRegistered v1 champion:", summary)
    return summary


if __name__ == "__main__":
    train_and_track()
