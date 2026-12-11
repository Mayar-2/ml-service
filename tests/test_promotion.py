import os
import subprocess
import sys
from pathlib import Path

from mlflow.tracking import MlflowClient


ROOT = Path(__file__).resolve().parents[1]


def run_script(script, tracking_uri, cwd):
    env = os.environ.copy()
    env["MLFLOW_TRACKING_URI"] = tracking_uri
    env["GIT_PYTHON_REFRESH"] = "quiet"

    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
    )


def test_promotion_gate(tmp_path):
    database = tmp_path / "mlflow.db"
    tracking_uri = f"sqlite:///{database}"

    first_training = run_script("train.py", tracking_uri, tmp_path)
    assert first_training.returncode == 0, first_training.stderr

    first_promotion = run_script("promote.py", tracking_uri, tmp_path)
    assert first_promotion.returncode == 0, first_promotion.stdout

    second_training = run_script("train.py", tracking_uri, tmp_path)
    assert second_training.returncode == 0, second_training.stderr

    second_promotion = run_script("promote.py", tracking_uri, tmp_path)
    assert second_promotion.returncode == 1
    assert "REJECTED" in second_promotion.stdout

    client = MlflowClient(tracking_uri=tracking_uri)

    production = client.get_model_version_by_alias(
        "iris-classifier", "production"
    )
    assert production.version == 1

    experiment = client.get_experiment_by_name("iris-classification")
    runs = client.search_runs([experiment.experiment_id])

    assert any(
        run.data.tags.get("promotion_decision") == "rejected"
        for run in runs
    )
