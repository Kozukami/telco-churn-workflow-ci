"""
modelling.py -- Workflow-CI entry point (Kriteria 3)
Proyek: Prediksi Customer Churn -- Telco Customer Churn Dataset

Berbeda dari `Membangun_model/modelling.py`, script ini dirancang untuk
dijalankan oleh GitHub Actions runner (non-interaktif, tanpa akses ke Google
Drive/Kaggle), sehingga data preprocessing (`train_final.csv`,
`train_balanced.csv`, `test_final.csv`, `preprocessor.pkl`) sudah disertakan
langsung di repo ini sebagai artefak hasil `automate_final.py`
(Kriteria 1, lihat namadataset_preprocessing pada submission utama).

Referensi desain workflow CI: Korontanis et al. (2025), "Streamlining ML
Training in Kubernetes: An MLOps Architecture with Kubeflow" -- pola retraining
otomatis yang dipicu oleh perubahan kode/data (di sini: git push) dan
mencatat setiap run sebagai artefak yang dapat dilacak, diadaptasi di sini
dari Kubeflow ke GitHub Actions + MLflow (skala lebih kecil, tanpa cluster
Kubernetes, sesuai kebutuhan submission).
"""

import os

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

TARGET_COL = "Churn"


def load_split(filename: str):
    df = pd.read_csv(filename)
    return df.drop(columns=[TARGET_COL]), df[TARGET_COL]


def main():
    mlflow.set_experiment("telco-churn-ci")
    mlflow.sklearn.autolog()

    X_train, y_train = load_split("train_balanced.csv")
    X_test, y_test = load_split("test_final.csv")

    with mlflow.start_run(run_name="ci_retrain"):
        model = RandomForestClassifier(
            n_estimators=300, max_depth=14, min_samples_leaf=1,
            max_features="sqrt", random_state=42, n_jobs=-1,
        )
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        metrics = {
            "test_accuracy": accuracy_score(y_test, preds),
            "test_precision": precision_score(y_test, preds),
            "test_recall": recall_score(y_test, preds),
            "test_f1": f1_score(y_test, preds),
            "test_roc_auc": roc_auc_score(y_test, proba),
        }
        for name, value in metrics.items():
            mlflow.log_metric(name, value)
            print(f"{name}: {value:.4f}")

        os.makedirs("ci_artifacts", exist_ok=True)
        import joblib
        joblib.dump(model, os.path.join("ci_artifacts", "best_model.pkl"))
        mlflow.log_artifact(os.path.join("ci_artifacts", "best_model.pkl"))


if __name__ == "__main__":
    main()
