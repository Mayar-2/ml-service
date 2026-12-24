
from unittest.mock import patch

import httpx
import pytest
from pydantic import ValidationError

from agent.tools import classify_iris, ML_API_URL


FEATURES = [5.1, 3.5, 1.4, 0.2]


# Verify all three prediction classes
@pytest.mark.parametrize(
    "prediction, expected_species",
    [
        (0, "Iris Setosa"),
        (1, "Iris Versicolor"),
        (2, "Iris Virginica"),
    ],
)
def test_classify_iris_success(
    prediction, expected_species
):
    with patch("agent.tools.httpx.post") as mock_post:

        mock_post.return_value.json.return_value = {
            "prediction": prediction
        }

        result = classify_iris(FEATURES)

        assert result["prediction"] == prediction
        assert result["species"] == expected_species

        mock_post.assert_called_once_with(
            f"{ML_API_URL}/predict",
            json={"features": FEATURES},
            timeout=15.0,
        )

        mock_post.return_value.raise_for_status.assert_called_once()


# Reject missing features before calling the API
def test_missing_features():
    with patch("agent.tools.httpx.post") as mock_post:

        with pytest.raises(ValidationError):
            classify_iris([5.1, 3.5])

        mock_post.assert_not_called()


# Reject invalid numerical values
def test_invalid_features():
    with patch("agent.tools.httpx.post") as mock_post:

        with pytest.raises(ValidationError):
            classify_iris([float("nan"), 3.5, 1.4, 0.2])

        mock_post.assert_not_called()


# Reject unknown prediction classes
def test_unknown_prediction():
    with patch("agent.tools.httpx.post") as mock_post:

        mock_post.return_value.json.return_value = {
            "prediction": 99
        }

        with pytest.raises(
            ValueError,
            match="Unknown prediction class",
        ):
            classify_iris(FEATURES)


# Handle unavailable prediction service
def test_prediction_connection_error():
    with patch("agent.tools.httpx.post") as mock_post:

        mock_post.side_effect = httpx.ConnectError(
            "ML service unavailable"
        )

        with pytest.raises(httpx.ConnectError):
            classify_iris(FEATURES)


# Handle prediction service timeout
def test_prediction_timeout():
    with patch("agent.tools.httpx.post") as mock_post:

        mock_post.side_effect = httpx.ReadTimeout(
            "Prediction timed out"
        )

        with pytest.raises(httpx.ReadTimeout):
            classify_iris(FEATURES)


# Handle HTTP errors from Part 1
def test_prediction_http_error():
    with patch("agent.tools.httpx.post") as mock_post:

        request = httpx.Request(
            "POST", f"{ML_API_URL}/predict"
        )

        response = httpx.Response(
            503, request=request
        )

        mock_post.return_value.raise_for_status.side_effect = (
            httpx.HTTPStatusError(
                "Service unavailable",
                request=request,
                response=response,
            )
        )

        with pytest.raises(httpx.HTTPStatusError):
            classify_iris(FEATURES)
