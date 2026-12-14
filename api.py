
import csv
import uuid
import threading
from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import shap

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


MODEL_FILE = "credit_model.joblib"
REFERENCE_FILE = "training_reference.csv"
AUDIT_FILE = "prediction_audit.csv"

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

audit_lock = threading.Lock()

app = FastAPI(
    title="Responsible AI Credit Scoring Service",
    description="Credit default prediction with SHAP explanations and audit logging.",
    version="1.0.0"
)

if not Path(MODEL_FILE).exists():
    raise FileNotFoundError("Credit model not found. Run train_model.py first.")

if not Path(REFERENCE_FILE).exists():
    raise FileNotFoundError("Training reference data not found. Run train_model.py first.")

model = joblib.load(MODEL_FILE)

reference_data = pd.read_csv(REFERENCE_FILE)[FEATURES]

imputer = model.named_steps["imputer"]
scaler = model.named_steps["scaler"]
classifier = model.named_steps["classifier"]

background = scaler.transform(
    imputer.transform(reference_data)
)

explainer = shap.LinearExplainer(
    classifier,
    background
)


class CreditApplication(BaseModel):
    annual_income: float = Field(gt=0)
    employment_years: float = Field(ge=0, le=60)
    credit_history_months: float = Field(ge=0)
    debt_to_income_ratio: float = Field(ge=0, le=5)
    credit_utilization: float = Field(ge=0, le=1)
    missed_payments_12m: int = Field(ge=0)
    previous_defaults: int = Field(ge=0, le=1)
    loan_amount: float = Field(gt=0)
    savings_balance: float = Field(ge=0)


def write_audit_log(prediction, probability, explanation):
    file_exists = Path(AUDIT_FILE).exists()

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": str(uuid.uuid4()),
        "predicted_default": int(prediction),
        "default_probability": round(float(probability), 6),
        "top_contributing_features": explanation
    }

    with audit_lock:
        with open(AUDIT_FILE, "a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=record.keys()
            )

            if not file_exists:
                writer.writeheader()

            writer.writerow(record)


@app.get("/")
def home():
    return {
        "service": "Responsible AI Credit Scoring",
        "status": "running",
        "prediction_endpoint": "/predict",
        "documentation": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "explainability": "SHAP enabled"
    }


@app.post("/predict")
def predict(application: CreditApplication):
    try:
        input_data = pd.DataFrame(
            [application.model_dump()],
            columns=FEATURES
        )

        transformed = scaler.transform(
            imputer.transform(input_data)
        )

        probability = classifier.predict_proba(
            transformed
        )[0, 1]

        prediction = int(probability >= 0.5)

        shap_values = explainer.shap_values(transformed)
        shap_values = np.asarray(shap_values)

        if isinstance(shap_values, list):
            contributions = np.asarray(shap_values[-1])[0]
        elif shap_values.ndim == 3:
            contributions = shap_values[0, :, -1]
        else:
            contributions = shap_values.reshape(-1)

        explanation = []

        for feature, value in zip(FEATURES, contributions):
            explanation.append({
                "feature": feature,
                "contribution": round(float(value), 6),
                "impact": (
                    "Increases default risk"
                    if value > 0
                    else "Decreases default risk"
                )
            })

        explanation.sort(
            key=lambda item: abs(item["contribution"]),
            reverse=True
        )

        top_explanations = explanation[:5]

        write_audit_log(
            prediction,
            probability,
            ", ".join(item["feature"] for item in top_explanations)
        )

        return {
            "prediction_id": str(uuid.uuid4()),
            "predicted_default": prediction,
            "result": (
                "Potential Default"
                if prediction == 1
                else "No Default Predicted"
            ),
            "default_probability": round(float(probability), 4),
            "explanations": top_explanations,
            "notice": "Educational demonstration only. Not a real credit decision."
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Prediction or explanation failed."
        ) from error
