# 🔄 Customer Churn Prediction — End-to-End MLOps Pipeline

> An end-to-end machine learning system that predicts customer churn using a production-ready MLOps stack with experiment tracking, containerization, and an interactive GUI.

---

## 📌 Project Overview

Customer churn is one of the most costly problems for subscription-based businesses. This project builds a **full MLOps pipeline** — from raw data ingestion to a deployed prediction API — to identify customers likely to churn, enabling proactive retention strategies.

---

## 🏗️ Architecture

```
Raw Data
   │
   ▼
Data Pipeline (preprocessing, feature engineering)
   │
   ▼
MLflow Experiment Tracking ──► Model Registry
   │
   ▼
Trained Model
   │
   ├──► FastAPI REST API
   │         │
   │         ▼
   │     GUI (Web Interface)
   │
   └──► Docker Container (reproducible deployment)
```

---

## 🚀 Tech Stack

| Layer | Technology |
|---|---|
| **API** | FastAPI |
| **ML Pipeline** | Scikit-learn Pipelines |
| **Experiment Tracking** | MLflow |
| **GUI** | Streamlit |
| **Containerization** | Docker |
| **Language** | Python 3.11 |
| **Data Processing** | Pandas, NumPy |
| **Modeling** | Scikit-learn, XGBoost *(update as needed)* |
| **Visualization** | Matplotlib, Seaborn |

---

## ✨ Features

- ✅ **End-to-end ML pipeline** — data ingestion → preprocessing → training → evaluation
- ✅ **MLflow tracking** — logs metrics, parameters, and artifacts for every experiment run
- ✅ **Model Registry** — version-controlled model management via MLflow
- ✅ **FastAPI backend** — RESTful API for real-time churn predictions
- ✅ **Interactive GUI** — user-friendly interface to input customer data and get predictions
- ✅ **Dockerized** — fully containerized for consistent, reproducible environments

---

## 📁 Project Structure

```
customer-churn/
│
├── API/                          # FastAPI service
│   ├── main.py                   # FastAPI app: loads model + encoder, exposes /predict
│   ├── Dockerfile
│   └── requirements.txt
│
├── app/                          # Streamlit GUI
│   ├── gui.py
│   ├── Dockerfile
│   └── requirements.txt
│
├── data/
│   └── churn_data.csv            # Raw dataset
│
├── pipelines/                    # Pipeline logic, one class per stage
│   ├── data_cleaning.py
│   ├── data_encoding.py
│   ├── data_splitting.py
│   ├── feature_engineering.py
│   └── trainingmodel.py
│
├── steps/                        # ZenML steps wrapping the pipeline classes
│   ├── cleaning.py
│   ├── encoding.py
│   ├── engineering.py
│   ├── spliting.py
│   └── training.py
│
├── mlflow/
│   └── Dockerfile                # MLflow tracking server image
│
├── mlruns/                       # MLflow experiment logs and model artifacts
├── run_pipeline.py               # cleaning → feature engineering → split → encode → train
├── docker-compose.yml            # mlflow + api + gui services
├── .devcontainer/
│   └── devcontainer.json
└── README.md
```

---

## ⚙️ Getting Started

### Prerequisites

- Docker (for the compose stack)
- Python 3.11 + pip (for running the pieces locally)

### 1. Clone the Repository

```bash
git clone https://github.com/mohamed-amrr/customer-churn.git
cd customer-churn
```

### 2. Run with Docker (Recommended)

```bash
docker compose up --build
```

That starts three services:

| Service | URL |
|---|---|
| MLflow | http://localhost:5000 |
| FastAPI | http://localhost:8000 (docs at `/docs`) |
| Streamlit GUI | http://localhost:8501 |

The API container mounts `./mlruns` at `/mlflow` and loads the model and the one-hot encoder from fixed paths inside it, so it serves the runs already committed under `mlruns/`.

### 3. Run Locally (without Docker)

There is no root `requirements.txt`; each service has its own.

```bash
# Train: cleaning → feature engineering → split → encode → train
pip install pandas mlflow xgboost scikit-learn zenml
python run_pipeline.py
```

```bash
# API
pip install -r API/requirements.txt
cd API && uvicorn main:app --reload
```

```bash
# GUI, in a second terminal
pip install -r app/requirements.txt
streamlit run app/gui.py
```

A few things to change before the local run:

- `run_pipeline.py` hardcodes Windows paths (`D:\Churn project\...`) for the dataset and for the MLflow tracking directory. Point them at your own checkout.
- `API/main.py` loads the model and the encoder from `/mlflow/...`, the path the compose file mounts. Locally, change those two paths to your own `mlruns` directory.
- In the GUI sidebar, set **API Endpoint** to `http://localhost:8000/predict` when the API runs outside Docker. Its default, `http://churn_api:8000/predict`, is the compose service name.

---

## 📊 MLflow Experiment Tracking

```bash
# Launch the MLflow UI
mlflow ui

# Open in browser
http://localhost:5000
```

Track and compare experiments including:
- Model accuracy, precision, recall, F1-score, AUC-ROC
- Hyperparameters for each run
- Saved model artifacts

The `Training Model` run committed under `mlruns/` logs a **ROC AUC of 0.8303** on a single 80/20 train/test split with a default `XGBClassifier`. One split, no tuning and no cross-validation, so read it as a baseline rather than a validated score.

---

## 🌐 API Usage

Once the FastAPI server is running, visit:

- **Swagger docs:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`

### Example Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 65.5,
    "TotalCharges": 786.0
  }'
```

All 19 fields are required. `prediction` is `"Yes"` when the predicted churn probability is above 0.3.

### Example Response

```json
{
  "probability": 0.62,
  "prediction": "Yes"
}
```

---

## 🔍 Key ML Pipeline Steps

1. **Data Cleaning** — handle missing values, duplicates, type casting
2. **Feature Engineering** — encode categoricals, scale numerics
3. **Pipeline Stages** — plain classes per stage in `pipelines/`, each wrapped in a ZenML step in `steps/`; the encoder and model are saved as separate MLflow artifacts
4. **MLflow Logging** — auto-logs params, metrics, and model artifact per run
5. **Model Selection** — compare runs in MLflow UI, register best model
6. **Serving** — load registered model in FastAPI for inference

---

## 👤 Author

**Mohamed Amr**
Faculty of Engineering, New Ismailia University (AI Engineering)
- GitHub: [@mohamed-amrr](https://github.com/mohamed-amrr)

---

## 📄 License

No license has been chosen for this project yet.
