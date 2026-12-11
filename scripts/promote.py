
import os
import sys

import joblib
import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME = "iris-classification"
MODEL_NAME = "iris-classifier"
MODEL_EXPORT_PATH = os.getenv(
    "MODEL_EXPORT_PATH", "models/model.joblib"
)


def evaluate(model, X_test, y_test):
    return accuracy_score(y_test, model.predict(X_test))


def export_production_model():
    """Export the currently approved Production model to a joblib file."""

    output_dir = os.path.dirname(MODEL_EXPORT_PATH)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    model = mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}@production"
    )

    temp_path = MODEL_EXPORT_PATH + ".tmp"

    try:
        joblib.dump(model, temp_path)
        os.replace(temp_path, MODEL_EXPORT_PATH)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    print(
        f"Production model exported successfully to: "
        f"{MODEL_EXPORT_PATH}"
    )


def record_decision(
    candidate_version,
    candidate_accuracy,
    production_version,
    production_accuracy,
    decision,
):
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="promotion-gate"):
        mlflow.log_param("candidate_version", candidate_version)
        mlflow.log_metric("candidate_accuracy", candidate_accuracy)

        if production_version is not None:
            mlflow.log_param("production_version", production_version)
            mlflow.log_metric("production_accuracy", production_accuracy)

        mlflow.set_tag("promotion_decision", decision)

        print(f"Promotion decision logged: {decision}")


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    # Step 1: Retrieve Candidate model
    try:
        candidate = client.get_model_version_by_alias(
            MODEL_NAME, "candidate"
        )
    except MlflowException:
        print("No candidate model found. Train a model first.")
        sys.exit(1)

    # Step 2: Prepare evaluation data
    data = load_iris()

    _, X_test, _, y_test = train_test_split(
        data.data,
        data.target,
        test_size=0.2,
        random_state=42,
        stratify=data.target,
    )

    # Step 3: Evaluate Candidate
    candidate_model = mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}@candidate"
    )

    candidate_accuracy = evaluate(
        candidate_model, X_test, y_test
    )

    print(f"Candidate version: {candidate.version}")
    print(f"Candidate accuracy: {candidate_accuracy:.4f}")

    # Step 4: Retrieve current Production model
    try:
        production = client.get_model_version_by_alias(
            MODEL_NAME, "production"
        )
    except MlflowException:
        production = None

    # Step 5: Initial Production promotion
    if production is None:
        client.set_registered_model_alias(
            MODEL_NAME, "production", str(candidate.version)
        )

        record_decision(
            candidate.version,
            candidate_accuracy,
            None,
            None,
            "initial_promotion",
        )

        print("Candidate promoted as initial Production.")

        export_production_model()
        return

    # Step 6: Check whether Candidate is already Production
    if str(production.version) == str(candidate.version):
        record_decision(
            candidate.version,
            candidate_accuracy,
            production.version,
            candidate_accuracy,
            "already_production",
        )

        print("Candidate is already Production. No change.")

        export_production_model()
        return

    # Step 7: Evaluate current Production model
    production_model = mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}@production"
    )

    production_accuracy = evaluate(
        production_model, X_test, y_test
    )

    print(f"Production version: {production.version}")
    print(f"Production accuracy: {production_accuracy:.4f}")

    # Step 8: Compare Candidate with Production
    if candidate_accuracy > production_accuracy:
        client.set_registered_model_alias(
            MODEL_NAME, "production", str(candidate.version)
        )

        decision = "promoted"
        print("PROMOTED: candidate outperformed Production.")

    else:
        decision = "rejected"
        print("REJECTED: candidate did not improve on Production.")

    # Step 9: Record promotion decision
    record_decision(
        candidate.version,
        candidate_accuracy,
        production.version,
        production_accuracy,
        decision,
    )

    # Step 10: Export the approved Production model
    export_production_model()

    if decision == "rejected":
        sys.exit(1)


if __name__ == "__main__":
    main()
