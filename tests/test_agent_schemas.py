
import pytest
from pydantic import ValidationError

from agent.schemas import (
    AgentRequest,
    AgentResponse,
    IrisFeatures,
)


# Test valid user message
def test_valid_agent_request():
    request = AgentRequest(
        message="Classify this Iris flower"
    )
    assert request.message == "Classify this Iris flower"


# Test empty user message
def test_empty_message_rejected():
    with pytest.raises(ValidationError):
        AgentRequest(message="")


# Test maximum input length
def test_long_message_rejected():
    with pytest.raises(ValidationError):
        AgentRequest(message="a" * 2001)


# Test input length boundary
def test_maximum_valid_message():
    request = AgentRequest(message="a" * 2000)
    assert len(request.message) == 2000


# Test valid Iris measurements
def test_valid_iris_features():
    features = IrisFeatures(
        features=[5.1, 3.5, 1.4, 0.2]
    )
    assert len(features.features) == 4


# Test missing measurements
def test_missing_features_rejected():
    with pytest.raises(ValidationError):
        IrisFeatures(features=[5.1, 3.5])


# Test extra measurements
def test_extra_features_rejected():
    with pytest.raises(ValidationError):
        IrisFeatures(
            features=[5.1, 3.5, 1.4, 0.2, 2.0]
        )


# Test invalid data type
def test_invalid_feature_type():
    with pytest.raises(ValidationError):
        IrisFeatures(
            features=["invalid", 3.5, 1.4, 0.2]
        )


# Test non-finite numerical values
@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_non_finite_features_rejected(invalid_value):
    with pytest.raises(ValidationError):
        IrisFeatures(
            features=[invalid_value, 3.5, 1.4, 0.2]
        )


# Test response without tool execution
def test_general_agent_response():
    response = AgentResponse(
        answer="Iris is a classification dataset."
    )

    assert response.tool_used is False
    assert response.prediction is None
    assert response.species is None


# Test response with tool execution
def test_classification_agent_response():
    response = AgentResponse(
        answer="The flower is Iris setosa.",
        tool_used=True,
        prediction=0,
        species="setosa",
    )

    assert response.tool_used is True
    assert response.prediction == 0
    assert response.species == "setosa"
