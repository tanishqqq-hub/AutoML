<div align="center">

# AutoML Studio

**An end-to-end automated machine-learning platform — upload a dataset, train and compare models, and serve predictions through a full-stack web application.**

[![Live Demo](https://img.shields.io/badge/Live_Demo-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://automl-chi.vercel.app/)
[![API Docs](https://img.shields.io/badge/API_Docs-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://automl-studio-api-g6w8.onrender.com/docs)

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Optuna](https://img.shields.io/badge/Optuna-2C5F8D?style=for-the-badge&logo=optuna&logoColor=white)](https://optuna.org/)
[![MLflow](https://img.shields.io/badge/MLflow-01948A?style=for-the-badge&logo=mlflow&logoColor=white)](https://mlflow.org/)

[![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)](https://github.com/tanishqqq-hub/AutoML/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

[**Try it live →**](https://automl-chi.vercel.app/)

</div>

---

## Overview

AutoML Studio is a production-grade, full-stack machine-learning workbench that automates the entire model-development lifecycle — from raw CSV ingestion to deployed prediction endpoints.

A user uploads a dataset, selects a target column, and the system automatically runs data validation, feature preprocessing, hyperparameter-optimised training across multiple model families, experiment tracking, and model evaluation — all surfaced through a modern React dashboard backed by a FastAPI REST API.

### Key Engineering Highlights

- **Full-stack deployment** — React frontend on Vercel, FastAPI backend on Render, CI/CD via GitHub Actions
- **Automated ML pipeline** — 6-stage orchestrator: ingestion → validation → preprocessing → training → evaluation → artifacts
- **Hyperparameter optimisation** — Optuna TPE sampler with configurable search spaces across 6 model families
- **Experiment tracking** — MLflow integration with nested runs, parameter/metric logging, and model registry
- **Data profiling** — automated Sweetviz EDA reports generated per experiment
- **Type-safe API** — Pydantic v2 request/response schemas with OpenAPI auto-documentation
- **Security hardening** — path-traversal prevention, filename sanitisation, CORS origin restriction
- **State persistence** — Zustand store with localStorage persistence across page refreshes

---

## Demo

<div align="center">

**[Live Application →](https://automl-chi.vercel.app/)**
**[API Documentation →](https://automl-studio-api-g6w8.onrender.com/docs)**

</div>

### Workflow

```
 Upload CSV  →  Configure Target  →  Train Models  →  View Leaderboard  →  Predict
     ↓                ↓                   ↓                  ↓                ↓
  Schema         Target             Optuna HPO          Metrics &         Single-row
  Detection      Suggestion         6 Models             Comparison        Inference
```

![Upload & Configure](screenshots/01-upload-configure.png)

![Dataset Configured](screenshots/02-dataset-configured.png)

![Training Complete](screenshots/03-training-complete.png)

![Results & Leaderboard](screenshots/04-results-leaderboard.png)

![Run Prediction](screenshots/05-run-prediction.png)

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| **Frontend** | React 18, Vite 5, Tailwind CSS 3, TanStack React Query 5, Zustand 4, Recharts, Lucide Icons |
| **Backend** | FastAPI, Pydantic v2, Uvicorn, Python 3.11 |
| **ML / Data** | scikit-learn, XGBoost, LightGBM, pandas, NumPy |
| **Optimisation** | Optuna (TPE sampler) |
| **Tracking** | MLflow |
| **Profiling** | Sweetviz |
| **CI/CD** | GitHub Actions |
| **Deployment** | Vercel (frontend), Render (backend) |

---

## Architecture

AutoML Studio follows a modular, full-stack architecture that separates the presentation layer, API orchestration, machine-learning pipeline, experiment tracking, and model inference.

The React frontend is deployed on Vercel and communicates with the FastAPI backend on Render through REST APIs. The backend manages dataset uploads, experiment orchestration, background training, result retrieval, and prediction requests.

The ML pipeline automates data ingestion, validation, preprocessing, model training, hyperparameter optimization, evaluation, and artifact generation.

### System Architecture

```mermaid
flowchart TB

    %% USER
    subgraph USER["USER LAYER"]
        Investor["Data Scientist / User"]
        Browser["Web Browser"]
        Investor --> Browser
    end

    %% FRONTEND
    subgraph FRONTEND["PRESENTATION LAYER | VERCEL"]
        SPA["React 18 + Vite"]
        Upload["Dataset Upload"]
        Configure["Experiment Configuration"]
        Dashboard["Training Dashboard"]
        Results["Model Leaderboard & Metrics"]
        PredictUI["Prediction Interface"]
        Store["Zustand State + localStorage"]

        SPA --> Upload
        SPA --> Configure
        SPA --> Dashboard
        SPA --> Results
        SPA --> PredictUI
        SPA --> Store
    end

    %% BACKEND
    subgraph BACKEND["API ORCHESTRATION LAYER | RENDER"]
        API["FastAPI REST API"]
        Validation["Upload & Request Validation"]
        JobStore["Experiment Store<br/>Thread-Safe In-Memory"]
        Worker["Background Training Worker"]
        Progress["Progress & Log Tracking"]
        Predictor["Cached Model Predictor"]

        API --> Validation
        Validation --> JobStore
        JobStore --> Worker
        Worker --> Progress
        API --> Predictor
    end

    %% ML PIPELINE
    subgraph PIPELINE["AUTOMATED MACHINE LEARNING PIPELINE"]
        Ingestion["1. Data Ingestion"]
        DataValidation["2. Data Validation"]
        Preprocessing["3. Feature Preprocessing"]
        Training["4. Model Training"]
        Evaluation["5. Model Evaluation"]
        Artifacts["6. Artifact Generation"]

        Ingestion --> DataValidation
        DataValidation --> Preprocessing
        Preprocessing --> Training
        Training --> Evaluation
        Evaluation --> Artifacts
    end

    %% TRAINING ENGINE
    subgraph ENGINE["MODEL TRAINING & OPTIMIZATION"]
        Detection["Task Detection<br/>Classification / Regression"]
        Optuna["Optuna TPE Sampler<br/>Hyperparameter Optimization"]

        subgraph MODELS["MODEL REGISTRY"]
            M1["Logistic / Ridge Regression"]
            M2["Random Forest"]
            M3["Gradient Boosting"]
            M4["XGBoost"]
            M5["LightGBM"]
        end

        Detection --> Optuna
        Optuna --> M1
        Optuna --> M2
        Optuna --> M3
        Optuna --> M4
        Optuna --> M5
    end

    %% TRACKING
    subgraph TRACKING["EXPERIMENT TRACKING & REPORTING"]
        MLflow["MLflow Tracking<br/>Parameters & Metrics"]
        Registry["MLflow Model Registry"]
        Sweetviz["Sweetviz EDA Reports"]
        Metrics["Evaluation Metrics & Leaderboard"]
        ModelArtifacts["Trained Model Artifacts"]

        MLflow --> Registry
    end

    %% INFERENCE
    subgraph INFERENCE["MODEL INFERENCE"]
        Loader["Cached Model Loader"]
        FeatureSchema["Feature Schema"]
        Prediction["Single-Row Prediction"]
    end

    %% FRONTEND REQUEST FLOW
    Browser --> SPA
    Upload -->|"CSV Upload"| API
    Configure -->|"Experiment Parameters"| API

    %% BACKEND PIPELINE FLOW
    Worker -->|"Execute Training Pipeline"| Ingestion
    Progress -->|"Live Status & Logs"| API

    %% ML FLOW
    DataValidation -->|"Validated Dataset"| Detection
    Training -->|"Selected Models"| Optuna
    M1 --> Evaluation
    M2 --> Evaluation
    M3 --> Evaluation
    M4 --> Evaluation
    M5 --> Evaluation

    %% REPORTING
    Ingestion -->|"Dataset Profiling"| Sweetviz
    Evaluation -->|"Log Experiment Results"| MLflow
    Evaluation --> Metrics
    Artifacts --> ModelArtifacts
    Artifacts --> Registry

    %% RESULTS
    API -->|"Experiment Status"| Dashboard
    API -->|"Metrics & Leaderboard"| Results

    %% PREDICTION
    PredictUI -->|"Prediction Request"| API
    API --> Predictor
    Predictor --> Loader
    Loader --> ModelArtifacts
    Predictor --> FeatureSchema
    FeatureSchema --> Prediction
    Prediction -->|"Prediction Output"| API
    API -->|"JSON Response"| PredictUI

    %% STYLING
    classDef user fill:#1e293b,stroke:#64748b,color:#ffffff
    classDef frontend fill:#172554,stroke:#3b82f6,color:#ffffff
    classDef backend fill:#312e81,stroke:#818cf8,color:#ffffff
    classDef pipeline fill:#064e3b,stroke:#10b981,color:#ffffff
    classDef engine fill:#164e63,stroke:#06b6d4,color:#ffffff
    classDef tracking fill:#713f12,stroke:#f59e0b,color:#ffffff
    classDef inference fill:#581c87,stroke:#c084fc,color:#ffffff

    class Investor,Browser user
    class SPA,Upload,Configure,Dashboard,Results,PredictUI,Store frontend
    class API,Validation,JobStore,Worker,Progress,Predictor backend
    class Ingestion,DataValidation,Preprocessing,Training,Evaluation,Artifacts pipeline
    class Detection,Optuna,M1,M2,M3,M4,M5 engine
    class MLflow,Registry,Sweetviz,Metrics,ModelArtifacts tracking
    class Loader,FeatureSchema,Prediction inference
```

### Architecture Components

| Layer | Components | Responsibility |
|---|---|---|
| Presentation | React, Vite, Zustand, Recharts | Dataset upload, experiment configuration, training progress, results and predictions |
| API Orchestration | FastAPI, Pydantic | Request validation, API routing and experiment management |
| Experiment Management | ExperimentStore, Background Worker | Thread-safe experiment state, background execution and progress tracking |
| Data Processing | Ingestion, Validation, Preprocessing | Dataset loading, quality checks, feature transformation |
| Model Training | Scikit-learn, XGBoost, LightGBM | Classification and regression model training |
| Optimization | Optuna TPE | Automated hyperparameter search |
| Evaluation | Scikit-learn Metrics | Model evaluation and leaderboard generation |
| Experiment Tracking | MLflow | Parameter tracking, metric logging and model registry |
| Data Profiling | Sweetviz | Automated exploratory data analysis |
| Inference | Cached Model Predictor | Load trained models and generate predictions |
| Deployment | Vercel, Render, GitHub Actions | Frontend hosting, backend hosting and CI/CD |

### Machine Learning Pipeline

The automated training pipeline consists of six sequential stages:

1. **Data Ingestion:** Load the uploaded CSV, detect the ML task type and generate Sweetviz profiling reports.
2. **Data Validation:** Check row counts, missing values, duplicates, zero-variance features and target integrity.
3. **Preprocessing:** Apply imputation, scaling and one-hot encoding using Scikit-learn's ColumnTransformer.
4. **Model Training:** Train multiple classification or regression models with Optuna-based hyperparameter optimization.
5. **Evaluation:** Calculate model performance metrics, compare candidates and generate a model leaderboard.
6. **Artifact Generation:** Generate trained model artifacts, experiment outputs and tracking records.

### Experiment Lifecycle

```text
Dataset Upload
      |
      v
Schema Detection & Target Suggestion
      |
      v
Experiment Configuration
      |
      v
Background Training Worker
      |
      v
Automated ML Pipeline
      |
      v
Model Evaluation & Comparison
      |
      v
Experiment Results & Artifacts
      |
      v
Cached Model Loading
      |
      v
Prediction API
```

### Deployment Architecture

| Component | Platform | Responsibility |
|---|---|---|
| Frontend | Vercel | React SPA hosting |
| Backend | Render | FastAPI application and background training |
| CI/CD | GitHub Actions | Linting, build validation and deployment workflow |
| Experiment Tracking | MLflow | Experiment parameters, metrics and model registry |
| Optimization | Optuna | Hyperparameter optimization |

The current experiment store is thread-safe but in-memory. It is designed for single-instance workloads and does not provide durable experiment-state persistence across process restarts.

---

## Project Structure

```
AUTO_ML_SELF/
├── api/                          # FastAPI REST API
│   ├── app.py                    # App factory, 7 endpoints, CORS, lifespan
│   ├── schemas.py                # Pydantic request/response models
│   ├── validators.py             # Upload, CSV, target, experiment validation
│   ├── job_store.py              # Thread-safe in-memory experiment store
│   ├── worker.py                 # Background training, progress ticker, log capture
│   └── predictor.py              # Cached model loader and inference engine
│
├── src/                          # ML pipeline library
│   ├── pipeline/
│   │   └── train_pipeline.py     # End-to-end orchestrator
│   ├── data_ingestion/           # CSV loading, task detection, Sweetviz
│   ├── data_validation/          # Row count, nulls, duplicates, variance
│   ├── preprocessing/            # sklearn ColumnTransformer pipeline
│   ├── model_engine/             # Model registry + Optuna search
│   ├── evaluation/               # Metrics, leaderboard, MLflow logging
│   └── utils/                    # Config, logging, artifacts, helpers
│
├── automl-studio-frontend/       # React SPA
│   └── src/
│       ├── api/client.js         # Axios instance + all API functions
│       ├── store/useStore.js     # Zustand global state (persisted)
│       ├── components/           # Layout, PageGuard
│       └── pages/                # Upload, Train, Results, Predict, NotFound
│
├── configs/config.yaml           # Single source of pipeline configuration
├── .github/workflows/            # CI (lint + build) and CD (Vercel deploy)
├── render.yaml                   # Render backend deployment config
├── pyproject.toml                # Ruff + Black linting configuration
└── requirements.txt              # Pinned Python dependencies
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- Node.js 18+ and npm 9+

### 1. Clone and install

```bash
git clone https://github.com/tanishqqq-hub/AutoML.git
cd AutoML
python -m venv .venv
```

```powershell
# Windows
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
cp automl-studio-frontend/.env.example automl-studio-frontend/.env.local
```

### 3. Start the backend

```bash
uvicorn api.app:app --reload --host 127.0.0.1 --port 8000
```

Interactive API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 4. Start the frontend

```bash
cd automl-studio-frontend
npm ci
npm run dev
```

Open [http://localhost:5173](http://localhost:5173)

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Liveness probe |
| `POST` | `/upload` | Upload CSV, return schema + target suggestion |
| `POST` | `/experiments/start` | Launch background training job |
| `GET` | `/experiments/{id}/status` | Poll progress, stage, and live logs |
| `GET` | `/experiments/{id}/results` | Fetch metrics and leaderboard |
| `GET` | `/experiments/{id}/features` | Get feature schema for inference |
| `POST` | `/experiments/{id}/predict` | Run single-row prediction |

### Example

```bash
# Upload a dataset
curl -F "file=@data/raw/Housing.csv" http://127.0.0.1:8000/upload

# Start training
curl -X POST http://127.0.0.1:8000/experiments/start \
  -H "Content-Type: application/json" \
  -d '{"file_path":"data/raw/Housing.csv","target_column":"price","test_size":0.2,"n_trials":5}'

# Predict (after training completes)
curl -X POST http://127.0.0.1:8000/experiments/EXPERIMENT_ID/predict \
  -H "Content-Type: application/json" \
  -d '{"features":{"area":7420,"bedrooms":4,"bathrooms":2,"stories":3}}'
```

---

## Model Capabilities

| Task | Models | Primary Metric |
| --- | --- | --- |
| **Classification** | Logistic Regression, Random Forest, Gradient Boosting, XGBoost, LightGBM | ROC-AUC |
| **Regression** | Ridge, Random Forest, Gradient Boosting, XGBoost, LightGBM | R² |

**Auto-detected task type** — a target with ≤20 unique values is treated as classification; otherwise regression.

**Built-in data quality checks:**
- Minimum row count enforcement
- Null-heavy column detection (configurable threshold)
- Duplicate row identification
- Zero-variance feature flagging
- Target column integrity validation

---

## Deployment

The application uses a **split deployment** architecture:

| Component | Platform | URL |
| --- | --- | --- |
| Frontend | Vercel | [automl-chi.vercel.app](https://automl-chi.vercel.app/) |
| Backend | Render | [automl-studio-api-g6w8.onrender.com](https://automl-studio-api-g6w8.onrender.com) |
| CI/CD | GitHub Actions | Lint → Build → Deploy on push to `main` |

### Environment Variables

| Variable | Platform | Purpose |
| --- | --- | --- |
| `VITE_API_BASE_URL` | Vercel | Backend API base URL |
| `CORS_ORIGINS` | Render | Allowed CORS origins (comma-separated) |

### CI/CD Pipeline

Every push to `main` triggers:

1. **Lint** — Ruff (Python) + ESLint (JavaScript)
2. **Build** — Vite production build verification
3. **Import check** — FastAPI application smoke test
4. **Deploy** — Auto-deploy frontend to Vercel

---

## Testing

```bash
# Backend smoke tests
python test_ingestor.py
python test_validation.py
python test_preprocessor.py
python test_trainer.py
python test_evaluator.py
python test_utils.py

# Linting
ruff check api/ src/

# Frontend build
cd automl-studio-frontend && npm run build
```

---

## Engineering Decisions

**Why in-memory job store?** Single-user workloads don't justify Redis/Celery overhead. The `ExperimentStore` uses a thread-safe dict with `threading.Lock` — upgrade path documented for multi-user scenarios.

**Why split deployment?** Vercel excels at static frontend hosting; Render provides persistent containers for the stateful FastAPI backend (background threads, file I/O, long-running training).

**Why Optuna over grid search?** TPE sampling converges faster on high-dimensional search spaces. Configurable `n_trials` per model balances exploration vs. compute cost.

**Why persisted Zustand store?** Browser refreshes during long training runs previously lost all state. `zustand/middleware` persist with `partialize` keeps only user-relevant state in localStorage.

---

## License

Released under the [MIT License](LICENSE).
