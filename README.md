# Retail Recommender System

> Personalized product recommendations using SVD collaborative filtering — trained via a Kubeflow Pipeline and served as a production Flask API on a minikube single-node Kubernetes cluster.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Model Performance](#model-performance)
- [Quick Start](#quick-start)
- [API Reference](#api-reference)
- [Kubernetes Deployment](#kubernetes-deployment)
- [KFP Training Pipeline](#kfp-training-pipeline)
- [Configuration](#configuration)
- [Auto-scaling](#auto-scaling)

---

## Overview

This project builds an end-to-end recommendation system on the [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) dataset. Customer purchase history is used to train an SVD matrix-factorization model that predicts how strongly a customer will respond to a given product, enabling personalised top-N recommendations.

**Key capabilities:**

| Feature | Detail |
|---|---|
| Algorithm | SVD (Singular Value Decomposition) via `scikit-surprise` |
| Rating signal | Normalised total transaction value (0 – 5 scale) |
| Training pipeline | Kubeflow Pipelines v2 (KFP 2.x) |
| Serving API | Flask 3 REST API |
| Deployment | Kubernetes (minikube) via `kubectl` |
| Auto-scaling | HorizontalPodAutoscaler (CPU 70% / Memory 80%) |

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    Kubeflow Pipeline (KFP)                    │
│                                                              │
│  online_retail_II.xlsx                                       │
│         │                                                    │
│         ▼                                                    │
│  ┌─────────────────┐                                         │
│  │ Data Preprocessing│ → preprocessed_data.csv              │
│  └────────┬────────┘                                         │
│           │                                                  │
│    ┌──────┴──────┐                                           │
│    ▼             ▼                                           │
│  ┌──────────┐ ┌──────────────────┐                          │
│  │  Model   │ │  Hyperparameter  │ → SVD_model.pkl          │
│  │ Training │ │     Tuning       │                          │
│  └──────┬───┘ └───────┬──────────┘                          │
│         └──────┬──────┘                                      │
│                ▼                                             │
│         ┌─────────────┐                                      │
│         │   Evaluate  │ → metrics.txt (RMSE, MAE, Coverage) │
│         └──────┬──────┘                                      │
│                ▼                                             │
│         ┌─────────────┐                                      │
│         │ Save Model  │ → final_recommendation_model.pkl    │
│         │             │   + model_metadata.json             │
│         └─────────────┘                                      │
└──────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌──────────────────────────────────────────────────────────────┐
│               Kubernetes (minikube)                          │
│                                                              │
│  ConfigMap ──► Deployment (Flask API)  ◄── HPA (1-5 pods)  │
│                     │                                        │
│               NodePort :30080                                │
│                     │                                        │
│        GET  /healthz                                         │
│        GET  /model/info                                      │
│        POST /recommend                                       │
│        POST /recommend/batch                                 │
└──────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
retail-recommender-minikube/
│
├── pipeline/                        # KFP component logic
│   ├── __init__.py
│   ├── data_preprocessing.py        # Clean & normalise raw data
│   ├── model_training.py            # Train SVD baseline
│   ├── hyperparameter_tuning.py     # GridSearchCV over SVD params
│   ├── evaluate_model.py            # RMSE, MAE, coverage, bias
│   └── save_model.py                # Persist + write metadata JSON
│
├── server.py                        # Flask serving API
├── kubeflow_pipeline.py             # KFP pipeline definition + compiler
│
├── Dockerfile                       # Multi-stage, non-root, healthcheck
├── requirements.txt                 # Pinned dependencies
│
├── deployment.yaml                  # Kubernetes Deployment + NodePort Service
├── configmap.yaml                   # Environment configuration
├── hpa.yaml                         # HorizontalPodAutoscaler
├── podspec.yaml                     # Standalone pod (dev / debug)
│
├── retail_recommendation_pipeline.yaml   # Compiled KFP pipeline v1
├── retail_recommendation_pipeline_2.yaml # Compiled KFP pipeline v2
├── data_preprocessing_component.yaml     # Standalone component spec
├── hyperparameter_tuning_component.yaml  # Standalone component spec
│
└── .gitignore
```

---

## Model Performance

Trained on the UCI Online Retail II dataset (UK-based online retailer, 2009-2011):

| Metric | Value |
|---|---|
| RMSE | **0.0199** |
| MAE | **0.0051** |
| Catalog Coverage | ~100% |
| Training set | 80% of transactions |
| Validation set | 20% of transactions |

---

## Quick Start

### Prerequisites

- Python 3.10+
- Docker
- minikube
- kubectl

### 1 — Clone & install

```bash
git clone https://github.com/HustlerKrishna1/retail-recommender-minikube.git
cd retail-recommender-minikube

pip install -r requirements.txt
```

### 2 — Build & load image into minikube

```bash
minikube start

# Point Docker CLI at minikube's daemon (no DockerHub push needed)
eval $(minikube docker-env)

docker build -t chapelfob80930/retail-recommendation-pipeline:latest .
```

### 3 — Deploy

```bash
kubectl apply -f configmap.yaml
kubectl apply -f deployment.yaml
kubectl apply -f hpa.yaml

kubectl rollout status deployment/retail-recommender
```

### 4 — Get the URL

```bash
minikube service retail-recommender --url
# e.g. http://192.168.49.2:30080
```

---

## API Reference

### `GET /healthz`

Liveness / readiness check.

```bash
curl http://localhost:30080/healthz
```

```json
{
  "status": "ok",
  "model_loaded": true,
  "catalog_size": 3684
}
```

---

### `GET /model/info`

Inspect the loaded model's hyperparameters and catalog stats.

```bash
curl http://localhost:30080/model/info
```

```json
{
  "model_type": "SVD",
  "loaded_at": "2025-04-14T10:00:00Z",
  "n_factors": 100,
  "n_epochs": 20,
  "lr_all": 0.005,
  "reg_all": 0.02,
  "catalog_size": 3684,
  "data_rows": 397924,
  "max_top_n": 50,
  "max_batch_size": 20
}
```

---

### `POST /recommend`

Top-N recommendations for a single customer.

```bash
curl -X POST http://localhost:30080/recommend \
  -H "Content-Type: application/json" \
  -d '{"customer_id": 12345, "top_n": 5}'
```

```json
{
  "customer_id": 12345,
  "top_n": 5,
  "inference_time_s": 0.041,
  "recommendations": [
    {"rank": 1, "stock_code": "85123A", "predicted_rating": 4.8821},
    {"rank": 2, "stock_code": "22423",  "predicted_rating": 4.7640},
    {"rank": 3, "stock_code": "47566",  "predicted_rating": 4.6103},
    {"rank": 4, "stock_code": "84879",  "predicted_rating": 4.5812},
    {"rank": 5, "stock_code": "20725",  "predicted_rating": 4.4990}
  ]
}
```

---

### `POST /recommend/batch`

Recommendations for up to 20 customers in one call.

```bash
curl -X POST http://localhost:30080/recommend/batch \
  -H "Content-Type: application/json" \
  -d '{"customer_ids": [12345, 12346, 12347], "top_n": 3}'
```

```json
{
  "top_n": 3,
  "inference_time_s": 0.123,
  "results": {
    "12345": [{"rank": 1, "stock_code": "85123A", "predicted_rating": 4.8821}, "..."],
    "12346": ["..."],
    "12347": ["..."]
  }
}
```

---

## Kubernetes Deployment

### Apply all manifests

```bash
kubectl apply -f configmap.yaml   # environment variables
kubectl apply -f deployment.yaml  # Deployment + NodePort Service
kubectl apply -f hpa.yaml         # HorizontalPodAutoscaler
```

### Useful commands

```bash
# Watch pods
kubectl get pods -w

# View logs
kubectl logs -f deployment/retail-recommender

# Check HPA scaling status
kubectl get hpa retail-recommender-hpa

# Scale manually
kubectl scale deployment/retail-recommender --replicas=3

# Open service in browser (minikube)
minikube service retail-recommender
```

---

## KFP Training Pipeline

The full ML pipeline is defined in `kubeflow_pipeline.py` and runs on [Kubeflow Pipelines](https://www.kubeflow.org/docs/components/pipelines/).

### Compile the pipeline

```bash
python kubeflow_pipeline.py
# outputs: retail_recommendation_pipeline.yaml
```

### Submit via KFP CLI

```bash
# Expose the KFP UI
kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8080:80

# Upload pipeline
kfp pipeline create -p retail_recommendation retail_recommendation_pipeline.yaml
```

### Pipeline stages

| Stage | Input | Output |
|---|---|---|
| `data_preprocessing` | `online_retail_II.xlsx` | `preprocessed_data.csv` |
| `model_training` | `preprocessed_data.csv` | `SVD_model.pkl` |
| `hyperparameter_tuning` | `preprocessed_data.csv` | `SVD_model.pkl` (best params) |
| `evaluate_model` | `preprocessed_data.csv` + `SVD_model.pkl` | `metrics.txt` |
| `save_model` | `SVD_model.pkl` | `final_recommendation_model.pkl` + `model_metadata.json` |

---

## Configuration

All runtime config is managed via `configmap.yaml` and injected as environment variables:

| Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `/app/models/final_recommendation_model.pkl` | Path to the trained model |
| `DATA_PATH` | `/app/data/preprocessed_data.csv` | Path to the catalog data |
| `MAX_RECOMMENDATIONS` | `50` | Max `top_n` per request |
| `MAX_BATCH_SIZE` | `20` | Max customers per batch request |
| `PORT` | `8080` | Flask server port |

---

## Auto-scaling

The HPA (`hpa.yaml`) automatically scales the deployment between 1 and 5 replicas based on resource utilisation:

- Scale **up** when average CPU > 70% or memory > 80%
- Scale **down** when utilisation drops below thresholds

```bash
# Monitor scaling in real time
kubectl get hpa retail-recommender-hpa -w
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.
