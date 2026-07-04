# Workflow-CI -- Telco Customer Churn (Kriteria 3)

Repo terpisah ini adalah isi dari tautan yang dimasukkan ke `Workflow-CI.txt`
pada submission utama. Berisi MLProject + GitHub Actions workflow yang
melatih ulang model secara otomatis setiap kali ada push ke folder ini.

## Isi

- `MLProject`, `conda.yaml` -- definisi environment & entry point MLflow Project.
- `modelling.py` -- training script (RandomForest, hyperparameter hasil tuning
  terbaik dari `Membangun_model/modelling_tuning.py`), sudah disertai data
  preprocessing (`train_final.csv`, `train_balanced.csv`, `test_final.csv`,
  `preprocessor.pkl`) supaya CI runner tidak butuh akses Kaggle/Google Drive.
- `.github/workflows/ci.yml` -- 3 tingkatan:
  - **Basic**: checkout -> setup conda env -> `mlflow run` (training + logging).
  - **Skilled**: commit artefak model (`ci_artifacts/best_model.pkl`) kembali
    ke repo ("Upload to GitHub" sebagai pengganti Google Drive) + upload
    sebagai GitHub Actions artifact.
  - **Advanced**: build & push Docker image serving ke Docker Hub
    (`docker/build-push-action`), dipakai oleh Kriteria 4 sebagai "pull Images".
- `Dockerfile`, `serving/` -- image serving yang dipush ke Docker Hub.

## Yang perlu Anda lakukan secara manual (di luar sandbox ini)

1. **Buat repository GitHub baru, visibility Public**, lalu push folder ini
   sebagai isi repo tsb (`git init && git add . && git commit -m "init" && git remote add origin <url> && git push`).
2. Isi `Workflow-CI.txt` pada submission utama dengan URL repo tsb.
3. **(Advanced)** Tambahkan secrets di repo GitHub: `Settings -> Secrets and
   variables -> Actions`:
   - `DOCKERHUB_USERNAME`
   - `DOCKERHUB_TOKEN` (Docker Hub -> Account Settings -> Security -> New Access Token)
4. Trigger workflow dengan push apa pun ke folder `Workflow-CI/`, lalu
   screenshot halaman **Actions** yang menunjukkan run sukses (hijau) sebagai
   `screenshoot_artifak.jpg` pada submission utama.
5. **(Advanced, DagsHub)** Jalankan `dagshub login` atau set env var
   `MLFLOW_TRACKING_URI` / token DagsHub, lalu jalankan
   `Membangun_model/modelling_tuning.py --dagshub-repo-owner <username> --dagshub-repo-name <repo>`
   supaya artefak run tersimpan online. Isi link-nya di `DagsHub.txt`.
