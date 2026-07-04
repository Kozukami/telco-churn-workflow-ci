"""
prometheus_exporter.py -- Kriteria 4
Definisi metrik Prometheus custom untuk sistem inference churn.

Referensi: Lakshmi et al. (2026), "Automated Machine Learning Deployment
System Using MLOps" dan Polisetty (2024), "Leveraging Databricks Pipelines
for Machine Learning Model Deployment and Monitoring" -- kedua paper ini
menjadi acuan pemilihan kategori metrik yang perlu dipantau pada sistem ML
in-production: (1) request-level metrics (throughput, error rate, latency)
untuk kesehatan service, (2) prediction-level metrics (distribusi kelas
prediksi, confidence) untuk mendeteksi model/prediction drift, dan (3)
input-level metrics (statistik fitur input) untuk mendeteksi data drift
sebelum berdampak ke performa model.

Modul ini hanya MENDEFINISIKAN metrik (Counter/Histogram/Gauge); nilainya
di-update oleh `inference.py` setiap kali menerima request prediksi.
"""

from prometheus_client import Counter, Gauge, Histogram

# --- Kategori 1: kesehatan service (request-level) ---
INFERENCE_REQUESTS_TOTAL = Counter(
    "inference_requests_total",
    "Total jumlah request ke endpoint /predict",
    ["endpoint"],
)
INFERENCE_ERRORS_TOTAL = Counter(
    "inference_errors_total",
    "Total jumlah request yang gagal diproses (exception saat prediksi)",
)
INFERENCE_LATENCY_SECONDS = Histogram(
    "inference_latency_seconds",
    "Waktu yang dibutuhkan untuk satu kali proses prediksi (detik)",
)

# --- Kategori 2: perilaku prediksi (prediction-level / drift proxy) ---
PREDICTIONS_TOTAL = Counter(
    "predictions_total",
    "Total prediksi per kelas (Yes/No churn)",
    ["predicted_class"],
)
PREDICTION_CONFIDENCE = Histogram(
    "prediction_confidence",
    "Distribusi confidence (probabilitas kelas churn) dari model",
    buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
CHURN_RATE_ROLLING = Gauge(
    "churn_rate_rolling",
    "Proporsi prediksi churn=Yes pada N request terakhir (rolling window)",
)

# --- Kategori 3: statistik input (data drift proxy) ---
AVG_INPUT_TENURE = Gauge(
    "avg_input_tenure_rolling",
    "Rata-rata tenure dari N request terakhir",
)
AVG_INPUT_MONTHLY_CHARGES = Gauge(
    "avg_input_monthly_charges_rolling",
    "Rata-rata MonthlyCharges dari N request terakhir",
)

# --- Kategori 4 (opsional, untuk mencapai >=10 metrik pada level Advanced) ---
MODEL_LOAD_TIMESTAMP = Gauge(
    "model_load_timestamp_seconds",
    "Unix timestamp saat model terakhir dimuat oleh service",
)
FEATURE_COUNT = Gauge(
    "model_feature_count",
    "Jumlah fitur input yang diharapkan oleh model saat ini",
)
SERVICE_UPTIME_SECONDS = Gauge(
    "service_uptime_seconds",
    "Lama service inference berjalan sejak start (detik)",
)
