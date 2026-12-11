import os

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME = "iris-classification"
MODEL_NAME = "iris-classifier"

def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    data = load_iris()
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = LogisticRegression(max_iter=300, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro")

    with mlflow.start_run() as run:
        mlflow.log_params({
            "model": "LogisticRegression",
            "max_iter": 300,
            "test_size": 0.2,
            "random_state": 42,
            "dataset": "Iris",
        })

        mlflow.log_metrics({
            "accuracy": accuracy,
            "macro_f1": macro_f1,
        })

        signature = infer_signature(X_train, model.predict(X_train))

        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=MODEL_NAME,
            signature=signature,
            input_example=X_train[:5],
        )

        client = MlflowClient()
        version = model_info.registered_model_version

        if version is None:
            versions = client.search_model_versions(
                f"name='{MODEL_NAME}'"
            )
            version = max(
                (int(v.version) for v in versions if v.run_id == run.info.run_id),
                default=None,
            )

        if version is None:
            raise RuntimeError("Could not find the registered model version.")

        client.set_registered_model_alias(
            MODEL_NAME, "candidate", str(version)
        )

        print(f"Run ID: {run.info.run_id}")
        print(f"Registered model: {MODEL_NAME}, version {version}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print("Candidate alias assigned.")

if __name__ == "__main__":
    main()
