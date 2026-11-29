"""Drift monitoring, v2 retraining, promotion, and holdout predictions.

Handbook sections 7 & 8 (PROBLEM.md):
  - PSI per numeric column (cleaned train vs later, 10 bins)
  - v1 MAE per locality group on later.csv
  - Retrain v2 on cleaned train + first 70% of later.csv (sorted by date)
  - Promote if v2 MAE on last 30% is >= 15% lower than v1
  - Predict holdout_features.csv with @champion model
  - Save predictions/holdout_predictions.csv
  - Fill monitoring section of reports/findings.yaml
"""

from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error

try:
    from .clean import clean_dataset, compute_file_sha256, load_params
    from .data_checks import FEATURE_COLS, NUMERIC_FEATURE_COLS
    from .train import build_pipeline
except ImportError:
    from clean import clean_dataset, compute_file_sha256, load_params
    from data_checks import FEATURE_COLS, NUMERIC_FEATURE_COLS
    from train import build_pipeline

TARGET_COL = "units_sold"


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between two numeric distributions (10 bins)."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)

    e_counts = np.histogram(expected, bins=edges)[0] / len(expected)
    a_counts = np.histogram(actual, bins=edges)[0] / len(actual)

    e_counts = np.where(e_counts == 0, 1e-4, e_counts)
    a_counts = np.where(a_counts == 0, 1e-4, a_counts)

    return float(np.sum((a_counts - e_counts) * np.log(a_counts / e_counts)))


def run_monitoring(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    params = load_params(params_path)
    psi_bins = int(params["monitoring"].get("psi_bins", 10))
    split_ratio = float(params["monitoring"].get("later_split_ratio", 0.7))
    promote_threshold = float(params["monitoring"].get("promote_threshold", 0.15))

    # ------------------------------------------------------------------ #
    # Load and clean data
    # ------------------------------------------------------------------ #
    raw_train = pd.read_csv(params["data"]["train_path"])
    later_df = pd.read_csv(params["data"]["later_path"])
    holdout_df = pd.read_csv(params["data"]["holdout_path"])
    data_sha256 = compute_file_sha256(params["data"]["train_path"])

    clean_train = clean_dataset(
        raw_train,
        cleaning_cfg=params.get("cleaning"),
        is_training=True,
    )
    clean_later = clean_dataset(
        later_df,
        cleaning_cfg=params.get("cleaning"),
        is_training=False,
    )

    # ------------------------------------------------------------------ #
    # 1. PSI: cleaned train vs later (10 bins, per numeric column)
    # ------------------------------------------------------------------ #
    psi_results: dict[str, float] = {}
    for col in NUMERIC_FEATURE_COLS:
        psi_results[col] = round(
            compute_psi(
                clean_train[col].to_numpy(),
                clean_later[col].to_numpy(),
                bins=psi_bins,
            ),
            4,
        )
    most_drifted = max(psi_results, key=lambda k: psi_results[k])
    print("PSI per column:", psi_results)
    print("Most drifted feature:", most_drifted)

    # ------------------------------------------------------------------ #
    # 2. v1 MAE per locality group on later.csv
    # ------------------------------------------------------------------ #
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    champion_model = joblib.load(params["output"]["model_path"])

    preds_later = champion_model.predict(clean_later[FEATURE_COLS])
    mae_by_group: dict[str, float] = {}
    for group in ["Old Town", "New Town", "Cantonment"]:
        mask = clean_later["locality"] == group
        if mask.sum() == 0:
            mae_by_group[group] = None
            continue
        mae_by_group[group] = round(
            float(mean_absolute_error(clean_later.loc[mask, TARGET_COL], preds_later[mask])),
            4,
        )
    worst_served = max(
        (k for k, v in mae_by_group.items() if v is not None),
        key=lambda k: mae_by_group[k],
    )
    print("MAE by locality (v1 on later.csv):", mae_by_group)
    print("Worst-served group:", worst_served)

    # ------------------------------------------------------------------ #
    # 3. Split later.csv by date: first 70% for retrain, last 30% for check
    # ------------------------------------------------------------------ #
    clean_later_sorted = clean_later.sort_values("date").reset_index(drop=True)
    split_idx = int(len(clean_later_sorted) * split_ratio)
    later_train_part = clean_later_sorted.iloc[:split_idx]
    later_check_part = clean_later_sorted.iloc[split_idx:]

    # ------------------------------------------------------------------ #
    # 4. v1 MAE on the last 30% check set
    # ------------------------------------------------------------------ #
    preds_v1_check = champion_model.predict(later_check_part[FEATURE_COLS])
    mae_v1_check = round(
        float(mean_absolute_error(later_check_part[TARGET_COL], preds_v1_check)), 4
    )
    print(f"v1 MAE on last 30% of later.csv: {mae_v1_check}")

    # ------------------------------------------------------------------ #
    # 5. Retrain v2 on cleaned train + first 70% of later.csv
    # ------------------------------------------------------------------ #
    retrain_df = pd.concat([clean_train, later_train_part], ignore_index=True)

    # Use best-performing model type from params (candidates[0] was the champion Ridge)
    best_candidate = params["model"]["candidates"][0]
    v2_pipe = build_pipeline(best_candidate["type"], dict(best_candidate.get("params", {})))
    v2_pipe.fit(retrain_df[FEATURE_COLS], retrain_df[TARGET_COL])

    preds_v2_check = v2_pipe.predict(later_check_part[FEATURE_COLS])
    mae_v2_check = round(
        float(mean_absolute_error(later_check_part[TARGET_COL], preds_v2_check)), 4
    )
    print(f"v2 MAE on last 30% of later.csv: {mae_v2_check}")

    # ------------------------------------------------------------------ #
    # 6. Promotion rule: promote if v2 MAE is >= 15% lower than v1
    # ------------------------------------------------------------------ #
    improvement = (mae_v1_check - mae_v2_check) / mae_v1_check
    decision = "promote" if improvement >= promote_threshold else "keep"
    print(
        f"Improvement: {improvement:.2%} | Threshold: {promote_threshold:.0%} | Decision: {decision}"
    )

    reg_name = params["mlflow"]["registered_model_name"]
    client = MlflowClient()

    with mlflow.start_run(run_name="v2_retrain") as run:
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("model_type", best_candidate["type"])
        mlflow.log_param("model_stage", "v2")
        mlflow.log_param("retrain_rows", len(retrain_df))
        mlflow.log_metric("mae_v2_check", mae_v2_check)
        mlflow.log_metric("mae_v1_check", mae_v1_check)
        mlflow.log_metric("psi_max", max(psi_results.values()))
        mlflow.sklearn.log_model(v2_pipe, name="model", serialization_format="cloudpickle")
        v2_run_id = run.info.run_id

    mv2 = mlflow.register_model(f"runs:/{v2_run_id}/model", reg_name)

    if decision == "promote":
        client.set_registered_model_alias(reg_name, "champion", mv2.version)
        final_model = v2_pipe
        joblib.dump(final_model, params["output"]["model_path"])
        print(f"v2 promoted to @champion (version {mv2.version}) and saved to {params['output']['model_path']}")
    else:
        final_model = champion_model
        print("v1 kept as @champion")

    # ------------------------------------------------------------------ #
    # 7. Predict holdout_features.csv with @champion model
    # ------------------------------------------------------------------ #
    holdout_clean = clean_dataset(
        holdout_df,
        cleaning_cfg=params.get("cleaning"),
        is_training=False,
    )
    holdout_preds = final_model.predict(holdout_clean[FEATURE_COLS])
    out_df = pd.DataFrame(
        {"record_id": holdout_clean["record_id"], "prediction": holdout_preds}
    )
    out_path = Path(params["output"]["predictions_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"Holdout predictions saved: {out_path} ({len(out_df)} rows)")

    # ------------------------------------------------------------------ #
    # 8. Update reports/findings.yaml monitoring section
    # ------------------------------------------------------------------ #
    findings_path = Path(params["output"]["findings_path"])
    with open(findings_path, "r", encoding="utf-8") as f:
        findings = yaml.safe_load(f)

    findings["tracking"]["champion_version"] = int(mv2.version) if decision == "promote" else int(findings["tracking"]["champion_version"])
    findings["monitoring"]["psi"] = {col: psi_results[col] for col in NUMERIC_FEATURE_COLS}
    findings["monitoring"]["most_drifted_feature"] = most_drifted
    findings["monitoring"]["mae_by_group"] = {
        "Old Town": mae_by_group.get("Old Town"),
        "New Town": mae_by_group.get("New Town"),
        "Cantonment": mae_by_group.get("Cantonment"),
    }
    findings["monitoring"]["worst_served_group"] = worst_served
    findings["monitoring"]["mae_v1_on_check"] = mae_v1_check
    findings["monitoring"]["mae_v2_on_check"] = mae_v2_check
    findings["monitoring"]["decision"] = decision

    with open(findings_path, "w", encoding="utf-8") as f:
        yaml.dump(findings, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

    print(f"findings.yaml updated: {findings_path}")
    return findings["monitoring"]


if __name__ == "__main__":
    run_monitoring()
