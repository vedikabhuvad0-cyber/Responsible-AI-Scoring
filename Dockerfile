
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN useradd --create-home appuser

COPY requirements-api.txt .

RUN pip install --no-cache-dir -r requirements-api.txt

COPY --chown=appuser:appuser api.py .
COPY --chown=appuser:appuser credit_model.joblib .
COPY --chown=appuser:appuser training_reference.csv .

RUN chown appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
