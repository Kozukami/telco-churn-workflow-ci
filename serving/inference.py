"""
inference.py -- Kriteria 4
FastAPI serving app untuk model churn hasil `Membangun_model/modelling_tuning.py`.

Setiap request ke /predict meng-update metrik yang didefinisikan di
`prometheus_exporter.py`, sehingga service ini sekaligus menjadi sumber
metrik bagi Prometheus lewat endpoint /metrics (port 8000).

Referensi: Asuah et al. (2025), "Optimizing SAP Machine Learning-based
Solutions through Custom API Integration" -- pola serving model lewat REST
API custom (bukan hanya `mlflow models serve` bawaan) diikuti di sini supaya
endpoint /metrics dan /predict bisa berjalan dalam satu proses yang sama,
sesuai kebutuhan integrasi dengan Prometheus.

Jalankan (nama file berprefix angka mengikuti struktur folder yang diminta
rubrik, sehingga perlu di-copy dulu ke nama modul yang valid sebelum
dijalankan uvicorn):
    cp "7.inference.py" inference.py
    uvicorn inference:app --host 0.0.0.0 --port 8000

Uji cepat:
    curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
      -d @sample_request.json
    curl http://localhost:8000/metrics
"""

import time

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from prometheus_exporter import (
    AVG_INPUT_MONTHLY_CHARGES,
    AVG_INPUT_TENURE,
    CHURN_RATE_ROLLING,
    FEATURE_COUNT,
    INFERENCE_ERRORS_TOTAL,
    INFERENCE_LATENCY_SECONDS,
    INFERENCE_REQUESTS_TOTAL,
    MODEL_LOAD_TIMESTAMP,
    PREDICTION_CONFIDENCE,
    PREDICTIONS_TOTAL,
    SERVICE_UPTIME_SECONDS,
)

app = FastAPI(title="Telco Churn Inference Service")

_SERVICE_START = time.time()
model = joblib.load("best_model.pkl")
preprocessor = joblib.load("preprocessor.pkl")

MODEL_LOAD_TIMESTAMP.set(time.time())
FEATURE_COUNT.set(len(getattr(model, "feature_names_in_", [])) or model.n_features_in_)

_ROLLING_WINDOW = 50
from collections import deque

_rolling_predictions = deque(maxlen=_ROLLING_WINDOW)
_rolling_tenure = deque(maxlen=_ROLLING_WINDOW)
_rolling_monthly_charges = deque(maxlen=_ROLLING_WINDOW)


class CustomerFeatures(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


@app.get("/")
def health():
    SERVICE_UPTIME_SECONDS.set(time.time() - _SERVICE_START)
    return {"status": "ok", "service": "telco-churn-inference"}


@app.get("/metrics")
def metrics():
    SERVICE_UPTIME_SECONDS.set(time.time() - _SERVICE_START)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
def predict(payload: CustomerFeatures):
    INFERENCE_REQUESTS_TOTAL.labels(endpoint="/predict").inc()
    start = time.time()
    try:
        df = pd.DataFrame([payload.model_dump()])
        X = preprocessor.transform(df)
        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0][1]

        label = "Yes" if pred == 1 else "No"
        PREDICTIONS_TOTAL.labels(predicted_class=label).inc()
        PREDICTION_CONFIDENCE.observe(float(proba))

        _rolling_predictions.append(pred)
        _rolling_tenure.append(payload.tenure)
        _rolling_monthly_charges.append(payload.MonthlyCharges)
        CHURN_RATE_ROLLING.set(sum(_rolling_predictions) / len(_rolling_predictions))
        AVG_INPUT_TENURE.set(sum(_rolling_tenure) / len(_rolling_tenure))
        AVG_INPUT_MONTHLY_CHARGES.set(sum(_rolling_monthly_charges) / len(_rolling_monthly_charges))

        return {"churn_prediction": label, "churn_probability": round(float(proba), 4)}
    except Exception as exc:
        INFERENCE_ERRORS_TOTAL.inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        INFERENCE_LATENCY_SECONDS.observe(time.time() - start)
