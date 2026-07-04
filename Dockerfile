# Dockerfile -- Kriteria 3 Advanced / Kriteria 4 Basic
# Image serving untuk model churn, di-build & di-push ke Docker Hub oleh
# GitHub Actions (.github/workflows/ci.yml), lalu di-pull di environment
# lokal untuk memenuhi syarat "serving model ... atau pull Images".

FROM python:3.11-slim

WORKDIR /app

COPY serving/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY serving/inference.py serving/prometheus_exporter.py ./
COPY ci_artifacts/best_model.pkl ./best_model.pkl
COPY preprocessor.pkl ./preprocessor.pkl

EXPOSE 8000
CMD ["uvicorn", "inference:app", "--host", "0.0.0.0", "--port", "8000"]
