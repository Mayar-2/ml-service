
# ML Service - System Architecture

## 1. Architecture Overview

The system consists of a machine learning training pipeline,
a FastAPI inference service, automated CI/CD, and Kubernetes deployment.

## 2. Architecture Diagram

```mermaid
flowchart TD
    A["Source Code - GitHub"]
    B["GitHub Actions CI/CD"]

    C["Run Tests"]
    D["Security Scan"]
    E["Build Docker Image"]
    F["Push Image to GHCR"]

    G["ML Training - Scikit-learn"]
    H["MLflow Tracking"]
    I["Model Promotion Gate"]

    J["FastAPI Application"]
    K["/health"]
    L["/predict"]
    M["/metrics"]

    N["Kubernetes - Minikube"]
    O["Deployment"]
    P["Service"]
    Q["Pod 1"]
    R["Pod 2"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F

    G --> H
    H --> I
    I --> J

    F --> N
    J --> N
    N --> O
    O --> Q
    O --> R
    Q --> P
    R --> P

    P --> K
    P --> L
    P --> M
```

## 3. Main Components

### Machine Learning
- Model training using Scikit-learn.
- Experiment tracking using MLflow.
- Model promotion gate.

### Application
- FastAPI inference service.
- Health monitoring.
- Prediction endpoint.
- Metrics endpoint.

### Automation
- Automated testing.
- Security scanning.
- Docker image building.
- Image publishing to GHCR.

### Deployment
- Kubernetes Deployment.
- Kubernetes Service.
- Readiness and Liveness probes.
- Resource requests and limits.

## 4. Deployment Strategy

The application is deployed locally using Minikube.

Kubernetes manifests are stored in the Git repository.
Application updates are performed by changing the image tag
and applying the updated manifests.
