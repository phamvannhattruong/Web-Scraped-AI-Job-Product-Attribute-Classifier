# Web-Scraped AI Job Attribute Classifier (End-to-End MLOps)

An end-to-end **Machine Learning & MLOps** system that scrapes live tech/AI job postings from multiple public web sources, validates data schemas, trains and benchmarks classical ML models with experiment tracking and model registry, serves real-time predictions via FastAPI + Streamlit in Docker, and monitors data & vocabulary drift.

---

## System Architecture

```mermaid
flowchart LR
    S["1. Multi-Source Web Scraper<br/>(Remotive, Arbeitnow, Jobicy)"] --> V["2. Pandera Validation<br/>& Leak-Free Cleaning"]
    V --> DVC["3. DVC Data & Pipeline<br/>Versioning"]
    DVC --> T["4. ML Training & Optuna<br/>(LR, HistGBDT, XGBoost)"]
    T --> MLF["5. MLflow Tracking &<br/>Champion Model Registry"]
    MLF --> API["6. FastAPI + Streamlit UI<br/>(Docker Compose)"]
    API --> PROM["7. Prometheus Metrics &<br/>Drift Monitoring (KS/PSI/OOV)"]
    PROM -. "Weekly GitHub Actions CT" .-> S
```

## Key Engineering Highlights
- **Real Web-Scraped Data (Zero Pre-built Datasets):** Polite, rate-limited, retry-enabled scrapers collecting 1,600+ live job postings across multiple public feeds, parsing raw HTML into clean text with deterministic fingerprint deduplication.
- **Automated Data Quality & Leakage Prevention:** Strict **Pandera** schema validation on raw and processed datasets; structured website tags used to derive ground-truth `role_category` labels are explicitly dropped before modeling to eliminate data leakage.
- **Training-Serving Skew Prevention:** Custom `TextStatsTransformer`, `TfidfVectorizer` (word + bigram), and `TruncatedSVD` (LSA) are encapsulated inside a single `scikit-learn Pipeline` artifact.
- **Experiment Tracking & Champion/Challenger Gate:** 5-fold Stratified Cross-Validation comparing **Logistic Regression**, **HistGradientBoosting**, and **XGBoost**, followed by **Optuna** tuning. All metrics, confusion matrices, classification reports, and model signatures are logged to **MLflow** and promoted to `@champion` only if exceeding the quality gate.
- **Production Serving & Observability:** Containerized **FastAPI** (`/predict`, `/predict/batch`, `/health`, `/metrics`), interactive **Streamlit** demo UI, **Prometheus** scraping, statistical **Data & NLP Vocabulary Drift** reporting (`KS-test`, `PSI`, `TVD`, `OOV rate`), and **GitHub Actions CI/CD/CT**.

---

## Model Benchmark Results

Evaluated on **1,554 cleaned live job postings** (1,243 train / 311 stratified test) across 5 role categories (`data_ai`, `devops_cloud`, `software_engineering`, `product_design`, `other`) with class imbalance handling (`class_weight="balanced"`):

| Run Name | Feature Representation | CV Macro-F1 | Test Macro-F1 | Test Weighted-F1 | Test Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`baseline_logistic_regression` (`@champion`)** | Sparse TF-IDF (1-2 gram) + Text Stats | **0.5984** | **0.6064** | 0.6362 | 0.6334 |
| `baseline_xgboost` | TF-IDF + TruncatedSVD (LSA) + Text Stats | 0.5797 | 0.5986 | **0.6876** | **0.6945** |
| `baseline_hist_gradient_boosting` | TF-IDF + TruncatedSVD (LSA) + Text Stats | 0.5456 | 0.5923 | 0.6787 | 0.6881 |
| `tuned_logistic_regression` (Optuna 20 trials) | Sparse TF-IDF (1-2 gram) + Text Stats | 0.6179 | 0.5814 | 0.6296 | 0.6302 |

> **Insight:** While Optuna improved 5-fold CV Macro-F1 to `0.6179`, it slightly overfit on the holdout test split (`0.5814`). The automated Champion/Challenger gate selected `baseline_logistic_regression` (`0.6064 >= 0.58`) and registered it as `job-role-classifier` v1 (`@champion`).

---

## Project Structure

```text
├── .github/workflows/
│   ├── ci.yml                  # Ruff lint, Pytest + coverage, Docker build checks
│   └── ct-scheduled.yml        # Weekly Continuous Training + drift report upload
├── configs/config.yaml         # Centralized pipeline configuration
├── docker/
│   ├── Dockerfile.api          # FastAPI serving container
│   └── Dockerfile.ui           # Streamlit demo UI container
├── monitoring/
│   ├── prometheus.yml          # Prometheus scrape config
│   └── reports/                # Generated JSON & HTML drift reports
├── src/
│   ├── scraper/                # Multi-source HTTP/HTML scrapers + CLI
│   ├── validation/             # Pandera schemas & leak-free cleaning
│   ├── features/               # scikit-learn feature & LSA pipeline
│   ├── models/                 # Training, Optuna tuning, MLflow registry, predictor
│   ├── serving/                # FastAPI app (with Prometheus) & Streamlit UI
│   └── monitoring/             # KS-test, PSI, TVD & NLP OOV drift monitor
├── tests/                      # Unit & API integration tests
├── dvc.yaml                    # Reproducible DVC pipeline stages
└── docker-compose.yml          # Full local serving & monitoring stack
```

---

## Quickstart

### 1. Local Setup (`pip + venv`)
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements-dev.txt
```

### 2. Run the Full MLOps Pipeline
```bash
# 1) Scrape live job postings
python -m src.scraper.run_scrape --config configs/config.yaml

# 2) Validate schema, clean text, and split train/test/reference
python -m src.validation.run_validation --config configs/config.yaml

# 3) Train models, tune with Optuna, and register Champion in MLflow
python -m src.models.train --config configs/config.yaml

# 4) Generate Data & Vocabulary Drift reports (JSON + HTML)
python -m src.monitoring.drift --config configs/config.yaml
```

### 3. View MLflow Experiment UI
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# Open http://localhost:5000
```

### 4. Serve with Docker Compose (API + Streamlit UI + Prometheus)
```bash
docker compose up --build
```
- **FastAPI Swagger Docs:** http://localhost:8000/docs
- **Streamlit Interactive Demo:** http://localhost:8501
- **Prometheus Metrics:** http://localhost:9090

### 5. Run Tests & Linter
```bash
ruff check src tests
pytest
```
