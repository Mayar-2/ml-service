# ML Service (AI381 – Production-Grade ML Service)

A small, reliable ML prediction service built with **FastAPI**, covered by automated tests and packaged with **Docker**.
This README is built up by the whole team; each member documents their own part.

---

## Part A – The Application, Tests and Docker image

### What this part does
- Serves a trained scikit-learn model through a REST API (FastAPI).
- Validates every request (Pydantic) and fails with clear error codes.
- Is covered by 14 automated tests (pytest).
- Is packaged as a small, secure Docker image (multi-stage, non-root user, healthcheck).

### Project structure (Part A)
```
app/
  __init__.py
  main.py          # FastAPI app: /health, /predict, /metrics
  schemas.py       # Pydantic request/response models
tests/
  test_api.py      # 13 pytest tests
scripts/
  make_dummy_model.py   # creates a placeholder model (iris + LogisticRegression)
models/
  model.joblib     # model file loaded at startup
Dockerfile
.dockerignore
pytest.ini
requirements.txt
```

### Run locally
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# only if models/model.joblib does not exist yet
python scripts/make_dummy_model.py

uvicorn app.main:app --reload --port 8001
```
Open http://localhost:8001/docs for the interactive API documentation.

> Port 8001 is used locally only to avoid clashing with other services on port 8000. Inside Docker the app always listens on 8000.

### Configuration
| Variable     | Default                | Meaning                          |
|--------------|------------------------|----------------------------------|
| `MODEL_PATH` | `models/model.joblib`  | Path of the model file to load   |

### API

| Method | Path       | Description                                   |
|--------|------------|-----------------------------------------------|
| GET    | `/health`  | Liveness check, also tells if the model is loaded |
| POST   | `/predict` | Returns a prediction for 4 input features     |
| GET    | `/metrics` | Number of predictions served so far           |

**Health**
```bash
curl http://localhost:8001/health
# {"status":"ok","model_loaded":true}
```

**Predict**
```bash
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
# {"prediction":0}
```

**Error codes**
| Code | When                                                        |
|------|-------------------------------------------------------------|
| 422  | Invalid input (wrong number of features, non-numeric, empty body) |
| 503  | The model is not loaded                                     |
| 500  | The model failed while predicting                           |
| 404  | Unknown path                                                |

### How the app works
1. On startup (`lifespan`) the app loads the model from `MODEL_PATH` into memory once, so requests are fast. If the file is missing, the app still starts and logs a warning; `/health` then reports `model_loaded: false` and `/predict` returns 503.
2. `/predict` validates the body with Pydantic (`features` must be exactly 4 numbers), calls `model.predict`, and returns the class as an `int`.
3. Every successful prediction increments a counter exposed on `/metrics`.
4. Errors are logged with `logger.exception` so problems can be debugged from the logs.

### Tests
```bash
pytest -v
```
13 tests, all running without a real model file (a `FakeModel` is injected), so they are fast and deterministic:

- `/health`: model loaded and model not loaded
- `/predict`: valid input, too few features, too many features, non-numeric values, empty body
- Failure handling: model not loaded (503), model raises an error (500)
- `/metrics`: returns 200 and the counter increments per prediction
- Unknown path returns 404
- The prediction type is `int`

`pytest.ini` sets `pythonpath = .` so tests can import the `app` package, locally and in CI.

### Docker
```bash
docker build -t ml-service .
docker run -p 8001:8000 ml-service
curl http://localhost:8001/health
```

Design choices in the `Dockerfile`:
- **Multi-stage build**: dependencies are installed in a builder stage, and only the installed packages are copied to the final image, which keeps it small.
- **Slim base image** (`python:3.11-slim`).
- **Non-root user** (`appuser`) for security.
- **`HEALTHCHECK`** calling `/health`, so Docker (and later Kubernetes) knows if the service is healthy.
- **`.dockerignore`** keeps `.venv`, tests, caches and `.git` out of the image, making builds faster and the image smaller.

### Design decisions and trade-offs
- **FastAPI + Pydantic**: automatic validation and free interactive docs at `/docs`.
- **Model loaded once at startup** instead of per request: faster, but the model is fixed until the service restarts.
- **Simple in-memory counter for `/metrics`**: easy and enough for this project; it resets on restart and is not shared across replicas (a real system would use Prometheus).
- **Placeholder model**: Part A uses a dummy iris model so the service can be developed and tested independently; the real model comes from the MLflow part.

---

## Part B – ML tracking, promotion gate and CI

### MLflow experiment tracking

`scripts/train.py` trains a Logistic Regression model on the Iris dataset using a reproducible stratified 80/20 train/test split.

MLflow records:
- Model parameters and dataset information.
- Accuracy and macro F1-score.
- Model artifacts, input signature, and example.
- Registered model versions.

Experiment: `iris-classification`
Registered model: `iris-classifier`

Each newly registered model receives the `candidate` alias.

### Model promotion gate

`scripts/promote.py` evaluates the candidate and compares its accuracy against the current Production model using the same test split.

Promotion rules:
1. The first candidate is promoted if no Production model exists.
2. If the candidate is already in Production, no change is made.
3. A candidate is promoted only if its accuracy is strictly higher.
4. Otherwise, promotion is rejected.

The decision and evaluation metrics are logged in MLflow. A rejected promotion exits with a non-zero status.

### Running MLflow locally

Install development dependencies, then run:

    pip install -r requirements-dev.txt
    python scripts/train.py
    python scripts/promote.py

The default tracking database is `mlflow.db` (SQLite). Set `MLFLOW_TRACKING_URI` to use another tracking server.

### Automated tests

Run the full test suite with `pytest -v`.

The suite contains 14 tests: 13 API tests and one promotion-gate test. The promotion test uses a temporary MLflow database to verify initial promotion, rejection of an equal-performing candidate, preservation of the Production alias, and logging of the rejection decision.

### Continuous integration

The workflow in `.github/workflows/ci.yml` runs three jobs:

- **Tests:** installs development dependencies and runs pytest.
- **Security:** scans development dependencies with `pip-audit`.
- **Build:** builds the Docker image after the test and security jobs pass.

Images are pushed to GitHub Container Registry only on pushes to `main`, tagged with both `latest` and the commit SHA. Other branch pushes and pull requests build the image without publishing it.

### Dependency separation and trade-offs

`requirements.txt` contains runtime dependencies only. `requirements-dev.txt` adds MLflow and testing tools, keeping development packages out of the production Docker image.

SQLite provides simple local experiment tracking. The fixed test split makes comparisons reproducible, while the strict accuracy-improvement rule prevents a candidate with an equal or worse score from replacing Production.

## Part C – Kubernetes (minikube), GitOps, runbook and cost
_To be written by Person C._

## Part C – Kubernetes (Minikube), GitOps, Runbook and Cost

### Kubernetes Architecture

The application is deployed locally using Kubernetes through Minikube.

The deployment consists of:

- A Kubernetes Deployment named `ml-service`.
- Two application replicas for availability.
- A Kubernetes ClusterIP Service exposing port 8000.
- Container images published to GitHub Container Registry (GHCR).

The application architecture is:

```text
                  GitHub Repository
                         |
                    GitHub Actions
                         |
                 Tests + Security Scan
                         |
                    Docker Build
                         |
                   GitHub GHCR
                         |
                    Kubernetes
                         |
                 Deployment (2 Pods)
                         |
                  ClusterIP Service
                         |
                 FastAPI Application
                   /health
                   /predict
                   /metrics
```

### Deployment Configuration

The Kubernetes configuration is stored in the `k8s/` directory.

Files:

- `k8s/deployment.yaml`
- `k8s/service.yaml`

The Deployment configuration includes:

| Setting | Value |
|---|---|
| Deployment name | ml-service |
| Replicas | 2 |
| Container port | 8000 |
| CPU request | 100m |
| CPU limit | 500m |
| Memory request | 128Mi |
| Memory limit | 512Mi |
| Readiness probe | /health |
| Liveness probe | /health |

The application uses readiness and liveness probes to monitor container health and availability.

### Kubernetes Service

The application is exposed internally through a ClusterIP Service.

| Setting | Value |
|---|---|
| Service name | ml-service |
| Service type | ClusterIP |
| Service port | 8000 |
| Target port | 8000 |

The Service selects application Pods using the label `app: ml-service`.

### Deploying the Application

Start Minikube:

```bash
minikube start
```

Apply the Kubernetes manifests:

```bash
kubectl apply -f k8s/
```

Check deployment status:

```bash
kubectl get deployments
kubectl get pods
kubectl get services
```

### Container Image Management

Docker images are built through GitHub Actions and published to GitHub Container Registry.

The Kubernetes Deployment references a versioned GHCR image using its Git commit SHA.

To update the application image:

```bash
kubectl set image deployment/ml-service \
  ml-service=ghcr.io/mayar-2/ml-service:IMAGE_TAG
```

Check rollout progress:

```bash
kubectl rollout status deployment/ml-service
```

### Reliability and Recovery

Kubernetes maintains the desired number of application replicas.

If an application Pod fails or is deleted, the Deployment controller creates a replacement Pod.

The project was tested by manually deleting an application Pod. Kubernetes successfully created a replacement and restored the Deployment to two available replicas.

### Rollback Strategy

Kubernetes rollout history can be inspected using:

```bash
kubectl rollout history deployment/ml-service
```

To return to the previous Deployment revision:

```bash
kubectl rollout undo deployment/ml-service
```

The rollback procedure was tested successfully, and the Deployment returned to two available replicas.

### Application Verification

The application was tested through Kubernetes port forwarding:

```bash
kubectl port-forward service/ml-service 8080:8000
```

The following endpoints were verified:

| Endpoint | Method | Expected Result |
|---|---|---|
| `/health` | GET | status: ok, model_loaded: true |
| `/predict` | POST | Returns a prediction |
| `/metrics` | GET | Returns the prediction request counter |

The final deployment using the GHCR image was successfully tested.

### GitOps-Style Deployment Workflow

The project uses version-controlled Kubernetes manifests stored in GitHub.

The deployment workflow is:

1. Update the application or container image.
2. Commit and push the changes to GitHub.
3. GitHub Actions runs automated tests and security scanning.
4. A Docker image is built and published to GHCR on pushes to `main`.
5. The Kubernetes manifest references the selected image version.
6. Apply the updated manifest to Minikube.
7. Verify the rollout and application health.

Deployment updates are applied using `kubectl`; a fully automated GitOps controller is not configured.

### Cost Estimation

The mandatory project deployment uses Minikube locally.

| Component | Cost |
|---|---:|
| Minikube | $0 |
| Kubernetes | $0 |
| FastAPI | $0 |
| Docker | $0 |
| Local development | No additional cloud hosting cost |

Hardware and electricity costs are excluded.

For an optional cloud deployment, Azure Container Apps could be considered.

Potential cloud costs include:

- CPU and memory consumption.
- Container Registry storage.
- Network data transfer.
- Logging and monitoring.
- Persistent storage, if required.

Actual cloud prices depend on the selected region, resource allocation, workload, and uptime.

### Conclusion

The project successfully integrates machine learning model training and tracking, production model promotion, API serving, containerization, continuous integration, and Kubernetes deployment.

The application was deployed using two Kubernetes replicas, and health checks, prediction requests, metrics, Pod recovery, and rollback procedures were verified.

