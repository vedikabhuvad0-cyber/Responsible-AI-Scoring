
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)


DATA_FILE = "credit_scoring_data.csv"
MODEL_FILE = "credit_model.joblib"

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


def load_data():
    data = pd.read_csv(DATA_FILE)

    X = data[FEATURES]
    y = data["default"].astype(int)

    return data, X, y


def build_model():
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])

    return model


def main():
    print("Loading credit scoring dataset...")

    data, X, y = load_data()

    print("Total records:", len(data))
    print("Training features:", FEATURES)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = build_model()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    print("\nRunning 5-Fold Cross-Validation...")

    cv_results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=["roc_auc", "f1"],
        n_jobs=1
    )

    print("\nCross-Validation Results")
    print("------------------------")
    print(
        "ROC AUC Mean:",
        round(cv_results["test_roc_auc"].mean(), 4)
    )
    print(
        "ROC AUC Std:",
        round(cv_results["test_roc_auc"].std(), 4)
    )
    print(
        "F1 Mean:",
        round(cv_results["test_f1"].mean(), 4)
    )
    print(
        "F1 Std:",
        round(cv_results["test_f1"].std(), 4)
    )

    print("\nTraining final model...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("\nTest Set Results")
    print("----------------")
    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("Precision:", round(precision_score(y_test, predictions), 4))
    print("Recall:", round(recall_score(y_test, predictions), 4))
    print("F1 Score:", round(f1_score(y_test, predictions), 4))
    print("ROC AUC:", round(roc_auc_score(y_test, probabilities), 4))

    print("\nClassification Report")
    print(classification_report(y_test, predictions))

    joblib.dump(model, MODEL_FILE)

    print("\nModel saved:", MODEL_FILE)

    test_results = data.loc[X_test.index, [
        "application_id", "age", "gender", "race"
    ]].copy()

    test_results["actual_default"] = y_test
    test_results["predicted_default"] = predictions
    test_results["default_probability"] = probabilities

    test_results.to_csv(
        "test_predictions.csv",
        index=False
    )

    X_train.to_csv(
        "training_reference.csv",
        index=False
    )

    metrics = pd.DataFrame({
        "Metric": [
            "CV ROC AUC Mean",
            "CV ROC AUC Std",
            "CV F1 Mean",
            "CV F1 Std",
            "Test Accuracy",
            "Test Precision",
            "Test Recall",
            "Test F1",
            "Test ROC AUC"
        ],
        "Value": [
            cv_results["test_roc_auc"].mean(),
            cv_results["test_roc_auc"].std(),
            cv_results["test_f1"].mean(),
            cv_results["test_f1"].std(),
            accuracy_score(y_test, predictions),
            precision_score(y_test, predictions),
            recall_score(y_test, predictions),
            f1_score(y_test, predictions),
            roc_auc_score(y_test, probabilities)
        ]
    })

    metrics.to_csv("evaluation_metrics.csv", index=False)

    print("\nGenerated files:")
    print("1. credit_model.joblib")
    print("2. test_predictions.csv")
    print("3. training_reference.csv")
    print("4. evaluation_metrics.csv")


if __name__ == "__main__":
    main()
