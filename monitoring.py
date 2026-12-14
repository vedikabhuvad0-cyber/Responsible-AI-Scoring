
import os
import numpy as np
import pandas as pd

from datetime import datetime, timezone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


DATA_FILE = "credit_scoring_data.csv"
REFERENCE_FILE = "training_reference.csv"
PREDICTIONS_FILE = "test_predictions.csv"
AUDIT_FILE = "prediction_audit.csv"

HISTORY_FILE = "monitoring_history.csv"
DRIFT_FILE = "drift_report.csv"

FEATURES = [
    "annual_income",
    "employment_years",
    "credit_history_months",
    "debt_to_income_ratio",
    "credit_utilization",
    "missed_payments_12m",
    "previous_defaults",
    "loan_amount",
    "savings_balance"
]

DRIFT_THRESHOLD = 0.20


def calculate_psi(reference, current):
    reference = pd.to_numeric(
        reference, errors="coerce"
    ).dropna()

    current = pd.to_numeric(
        current, errors="coerce"
    ).dropna()

    if len(reference) == 0 or len(current) == 0:
        return np.nan

    bins = np.unique(
        np.quantile(
            reference,
            np.linspace(0, 1, 11)
        )
    )

    if len(bins) < 2:
        return 0.0

    bins[0] = -np.inf
    bins[-1] = np.inf

    reference_counts = np.histogram(
        reference, bins=bins
    )[0]

    current_counts = np.histogram(
        current, bins=bins
    )[0]

    reference_pct = (
        reference_counts + 0.5
    ) / (len(reference) + 0.5 * len(reference_counts))

    current_pct = (
        current_counts + 0.5
    ) / (len(current) + 0.5 * len(current_counts))

    psi = np.sum(
        (current_pct - reference_pct)
        * np.log(current_pct / reference_pct)
    )

    return float(psi)


def check_data_quality(data):
    missing_cells = int(data.isna().sum().sum())
    duplicate_rows = int(data.duplicated().sum())

    total_cells = data.shape[0] * data.shape[1]

    missing_percentage = (
        missing_cells / total_cells * 100
        if total_cells else 0
    )

    return {
        "total_records": len(data),
        "missing_cells": missing_cells,
        "missing_percentage": round(missing_percentage, 4),
        "duplicate_rows": duplicate_rows
    }


def check_data_drift(reference, current):
    results = []

    for feature in FEATURES:
        psi = calculate_psi(
            reference[feature],
            current[feature]
        )

        status = (
            "Drift Detected"
            if pd.notna(psi) and psi >= DRIFT_THRESHOLD
            else "No Significant Drift"
        )

        results.append({
            "feature": feature,
            "psi": round(psi, 6) if pd.notna(psi) else np.nan,
            "status": status
        })

    report = pd.DataFrame(results)
    report.to_csv(DRIFT_FILE, index=False)

    drifted = int(
        (report["status"] == "Drift Detected").sum()
    )

    valid_psi = report["psi"].dropna()

    average_psi = (
        float(valid_psi.mean())
        if len(valid_psi) else np.nan
    )

    return report, drifted, average_psi


def check_model_performance(predictions):
    y_true = predictions["actual_default"].astype(int)
    y_pred = predictions["predicted_default"].astype(int)
    probabilities = predictions["default_probability"].astype(float)

    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(
            precision_score(y_true, y_pred, zero_division=0), 4
        ),
        "recall": round(
            recall_score(y_true, y_pred, zero_division=0), 4
        ),
        "f1_score": round(
            f1_score(y_true, y_pred, zero_division=0), 4
        ),
        "roc_auc": round(
            roc_auc_score(y_true, probabilities), 4
        )
    }


def check_api_audit():
    if not os.path.exists(AUDIT_FILE):
        return {
            "api_audit_records": 0,
            "average_api_default_probability": np.nan
        }

    audit = pd.read_csv(AUDIT_FILE)

    if audit.empty:
        average_probability = np.nan
    else:
        average_probability = pd.to_numeric(
            audit["default_probability"],
            errors="coerce"
        ).mean()

    return {
        "api_audit_records": len(audit),
        "average_api_default_probability": (
            round(float(average_probability), 4)
            if pd.notna(average_probability)
            else np.nan
        )
    }


def save_monitoring_history(metrics):
    history = pd.DataFrame([metrics])

    history.to_csv(
        HISTORY_FILE,
        mode="a",
        header=not os.path.exists(HISTORY_FILE),
        index=False
    )


def main():
    print("Starting Responsible AI Monitoring...")

    required_files = [
        DATA_FILE,
        REFERENCE_FILE,
        PREDICTIONS_FILE
    ]

    for file in required_files:
        if not os.path.exists(file):
            raise FileNotFoundError(
                f"Required file not found: {file}"
            )

    current = pd.read_csv(DATA_FILE)
    reference = pd.read_csv(REFERENCE_FILE)
    predictions = pd.read_csv(PREDICTIONS_FILE)

    print("\n1. Data Quality Monitoring")

    quality = check_data_quality(current)

    for key, value in quality.items():
        print(f"{key}: {value}")

    print("\n2. Data Drift Monitoring")

    drift_report, drifted, average_psi = check_data_drift(
        reference, current
    )

    print(drift_report.to_string(index=False))
    print("\nFeatures with drift:", drifted)
    print("Average PSI:", round(average_psi, 6))

    print("\n3. Model Performance Monitoring")

    performance = check_model_performance(predictions)

    for key, value in performance.items():
        print(f"{key}: {value}")

    print("\n4. API Audit Monitoring")

    api_audit = check_api_audit()

    for key, value in api_audit.items():
        print(f"{key}: {value}")

    metrics = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **quality,
        "features_with_drift": drifted,
        "average_psi": average_psi,
        **performance,
        **api_audit
    }

    save_monitoring_history(metrics)

    print("\nMonitoring completed successfully!")
    print("\nGenerated files:")
    print("1. drift_report.csv")
    print("2. monitoring_history.csv")


if __name__ == "__main__":
    main()
