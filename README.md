# Deploy a Responsible AI Scoring Service

## Project Overview

This project demonstrates an end-to-end Responsible AI Credit Scoring Service using Machine Learning, FastAPI, SHAP, Fairlearn, Streamlit, and Docker.

The system predicts potential credit defaults, explains individual predictions, monitors fairness across sensitive attributes, and tracks model performance and data drift.

This is an educational demonstration using a synthetic dataset. It is not intended for real lending or credit approval decisions.

## Objectives

- Build a credit scoring machine learning model.
- Deploy the model using a REST API.
- Provide prediction explanations using SHAP.
- Monitor potential bias across age, gender, and race.
- Track prediction drift and data quality.
- Maintain prediction audit logs.
- Containerize the API using Docker.

## Technologies Used

- Python 3.13
- NumPy
- Pandas
- Scikit-learn
- FastAPI
- Uvicorn
- SHAP
- Fairlearn
- Streamlit
- Matplotlib
- Joblib
- Docker

## Dataset Information

Dataset file: `credit_scoring_data.csv`

Total records: 12,000

The synthetic dataset contains:

- Age
- Gender
- Race
- Annual Income
- Employment Years
- Credit History
- Debt-to-Income Ratio
- Credit Utilization
- Missed Payments
- Previous Defaults
- Loan Amount
- Savings Balance
- Default

The target column is `default`:

- 0 = No Default
- 1 = Default

Age, Gender, and Race are excluded from model training and used for fairness auditing.

## Machine Learning Model

The project uses Logistic Regression with a Scikit-learn Pipeline.

Pipeline steps:

1. Missing Value Imputation
2. Standard Scaling
3. Logistic Regression Classification

The model is saved using Joblib.

Model file: `credit_model.joblib`

## Model Evaluation

The model was evaluated using Stratified 5-Fold Cross-Validation.

| Metric | Result |
|---|---:|
| Cross-Validation ROC AUC Mean | 0.7177 |
| ROC AUC Standard Deviation | 0.0186 |
| Cross-Validation F1 Mean | 0.3798 |
| F1 Standard Deviation | 0.0195 |
| Test Accuracy | 0.7350 |
| Test Precision | 0.6168 |
| Test Recall | 0.2885 |
| Test F1 Score | 0.3931 |
| Test ROC AUC | 0.7092 |

## REST API

The project uses FastAPI to expose the credit scoring model as a REST API.

### Available Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Service information |
| GET | `/health` | Health check |
| POST | `/predict` | Credit default prediction |

Interactive API documentation:

`http://127.0.0.1:8000/docs`

The prediction response includes:

- Prediction ID
- Predicted default result
- Default probability
- SHAP feature explanations

## Explainability Using SHAP

SHAP is integrated into the prediction API.

It identifies the features contributing most to each prediction and indicates whether they increase or decrease the model's predicted default risk.

The explanations describe model behavior, not actual causal effects.

## Bias Monitoring Dashboard

The project uses Streamlit and Fairlearn to monitor model performance across sensitive groups.

Sensitive attributes:

- Age Group
- Gender
- Race

Dashboard metrics include:

- Accuracy
- Precision
- Recall
- F1 Score
- Selection Rate
- False Positive Rate
- False Negative Rate
- Demographic Parity Difference
- Equalized Odds Difference

Run the dashboard:

```bash
python -m streamlit run fairness_dashboard.py
```

Dashboard URL:

`http://localhost:8501`

## Model Monitoring

The monitoring module checks:

1. Data Quality
2. Prediction Drift using Population Stability Index (PSI)
3. Model Performance
4. API Audit Logs

Generated monitoring files:

- `drift_report.csv`
- `monitoring_history.csv`
- `prediction_audit.csv`

The monitoring results are intended for demonstration and require real production data for meaningful production drift assessment.

## Docker Deployment

The API can be containerized using Docker.

### Build Docker Image

```bash
docker build -t responsible-ai-scoring .
```

### Run Docker Container

```bash
docker run -p 8000:8000 responsible-ai-scoring
```

### Test API

Open:

`http://localhost:8000/docs`

## Environment Setup

### Step 1: Create Virtual Environment

```bash
python -m venv venv
```

### Step 2: Activate Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Generate Dataset

```bash
python generate_data.py
```

### Step 5: Train Model

```bash
python train_model.py
```

### Step 6: Start API

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

### Step 7: Start Fairness Dashboard

Open another terminal:

```bash
python -m streamlit run fairness_dashboard.py
```

### Step 8: Run Monitoring

```bash
python monitoring.py
```

## Security Best Practices

- Use HTTPS in production.
- Apply authentication and authorization to prediction endpoints.
- Validate all incoming API data.
- Avoid storing unnecessary personal information in audit logs.
- Protect model files and application secrets.
- Restrict network access to internal services.
- Run containers with non-root users.
- Monitor application errors and unusual API activity.

## Rollback Strategy

1. Keep previous stable model versions.
2. Save model files with version identifiers.
3. Monitor model performance after deployment.
4. Stop the current container if critical errors occur.
5. Deploy the previously tested Docker image or model version.
6. Verify API health and prediction functionality after rollback.

## Project Structure

```text
Responsible_AI_Scoring/
│
├── generate_data.py
├── credit_scoring_data.csv
├── train_model.py
├── credit_model.joblib
├── training_reference.csv
├── test_predictions.csv
├── evaluation_metrics.csv
├── api.py
├── prediction_audit.csv
├── fairness_dashboard.py
├── monitoring.py
├── drift_report.csv
├── monitoring_history.csv
├── requirements.txt
├── Dockerfile
└── README.md
```

## Conclusion

This project demonstrates a Responsible AI Scoring Service combining Machine Learning, REST API deployment, SHAP explainability, fairness monitoring, model monitoring, audit logging, and Docker containerization.

It highlights the importance of transparency, fairness, monitoring, and responsible model deployment in AI-based financial applications.

**Disclaimer:** This project uses synthetic data for educational purposes. Its predictions and fairness metrics must not be treated as evidence of real-world creditworthiness, legal compliance, or production readiness.