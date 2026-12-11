
# ML Service - Runbook

## 1. Prerequisites
- Docker Desktop
- Minikube
- kubectl
- Git

## 2. Start Minikube

```bash
minikube start
```

## 3. Deploy the Application

```bash
kubectl apply -f k8s/
```

## 4. Check Deployment

```bash
kubectl get deployments
kubectl get pods
kubectl get services
```

## 5. Access the Application

```bash
minikube service ml-service
```

## 6. Check Application Health

Open the service URL and access:

```text
/health
```

## 7. View Application Logs

```bash
kubectl logs deployment/ml-service
```

## 8. Restart Deployment

```bash
kubectl rollout restart deployment/ml-service
```

## 9. Rollback

```bash
kubectl rollout undo deployment/ml-service
```

## 10. Common Problems

### Pods are not running
```bash
kubectl describe pods
```

### Application logs
```bash
kubectl logs deployment/ml-service
```

### Service not accessible
```bash
kubectl get services
kubectl get endpoints ml-service
```

## 11. Deployment Verification and Reliability Tests

### Deployment Status
- Desired replicas: 2
- Available replicas: 2
- Pod status: Running
- Container restarts: 0

### Health and Prediction Verification
The following endpoints were tested successfully through Kubernetes Service using port forwarding:

- GET /health: status ok, model_loaded true.
- GET /metrics: returned the request counter.
- POST /predict: successfully returned prediction 2.

### Pod Failure Recovery
One application Pod was manually deleted to simulate a failure.
Kubernetes automatically created a replacement Pod.
The Deployment returned to 2/2 available replicas.

### Rollback Verification
The Deployment rollout history was inspected.
A test update was performed, followed by:

kubectl rollout undo deployment/ml-service

The rollback completed successfully.
The Deployment returned to 2/2 available replicas.
