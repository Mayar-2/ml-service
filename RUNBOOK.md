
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
