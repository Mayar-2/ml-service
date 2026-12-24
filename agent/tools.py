
import os

import httpx

from agent.schemas import IrisFeatures


# Existing Part 1 prediction service
ML_API_URL = os.getenv(
    "ML_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")


# Iris class labels
CLASS_NAMES = {
    0: "Iris Setosa",
    1: "Iris Versicolor",
    2: "Iris Virginica"
}


# Tool definition provided to the LLM
IRIS_TOOL = {
    "type": "function",
    "function": {
        "name": "classify_iris",
        "description": (
            "Classify an Iris flower using the trained "
            "machine learning model from Part 1."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "features": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": (
                        "Four measurements in centimeters: "
                        "sepal length, sepal width, "
                        "petal length, petal width."
                    )
                }
            },
            "required": ["features"]
        }
    }
}


def classify_iris(features: list[float]) -> dict:
    """Call the existing Part 1 prediction API."""

    # Validate the four input features
    validated = IrisFeatures(features=features)

    # Send the measurements to the ML service
    response = httpx.post(
        f"{ML_API_URL}/predict",
        json=validated.model_dump(),
        timeout=15.0
    )

    # Detect HTTP errors
    response.raise_for_status()

    # Read the actual model prediction
    prediction = response.json()["prediction"]

    if prediction not in CLASS_NAMES:
        raise ValueError("Unknown prediction class")

    return {
        "prediction": prediction,
        "species": CLASS_NAMES[prediction]
    }
