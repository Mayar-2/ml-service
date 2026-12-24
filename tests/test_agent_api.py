
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from agent.api import app
from agent.schemas import AgentResponse


client = TestClient(app)


# Test Agent API health endpoint
def test_agent_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# Test successful classification
def test_agent_classification():
    with patch("agent.api.run_agent") as mock_agent:

        mock_agent.return_value = AgentResponse(
            answer="The flower is Iris Setosa.",
            tool_used=True,
            prediction=0,
            species="Iris Setosa",
        )

        message = "Classify 5.1, 3.5, 1.4, 0.2"

        response = client.post(
            "/agent",
            json={"message": message},
        )

        assert response.status_code == 200

        data = response.json()

        assert data["tool_used"] is True
        assert data["prediction"] == 0
        assert data["species"] == "Iris Setosa"
        assert data["answer"] == "The flower is Iris Setosa."

        mock_agent.assert_called_once_with(message)


# Test general questions without tool execution
def test_agent_general_question():
    with patch("agent.api.run_agent") as mock_agent:

        mock_agent.return_value = AgentResponse(
            answer="Iris is a classification dataset.",
            tool_used=False,
        )

        response = client.post(
            "/agent",
            json={"message": "What is Iris?"},
        )

        assert response.status_code == 200

        data = response.json()

        assert data["tool_used"] is False
        assert data["prediction"] is None
        assert data["species"] is None


# Test invalid request bodies
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"message": ""},
        {"message": "a" * 2001},
        {"message": 123},
        {"message": None},
    ],
)
def test_invalid_agent_request(payload):
    with patch("agent.api.run_agent") as mock_agent:

        response = client.post(
            "/agent",
            json=payload,
        )

        assert response.status_code == 422

        mock_agent.assert_not_called()


# Test missing request body
def test_missing_request_body():
    response = client.post("/agent")

    assert response.status_code == 422


# Test upstream timeout
def test_agent_timeout():
    with patch("agent.api.run_agent") as mock_agent:

        mock_agent.side_effect = httpx.ReadTimeout(
            "Request timed out"
        )

        response = client.post(
            "/agent",
            json={"message": "Classify this flower"},
        )

        assert response.status_code == 504

        assert response.json()["detail"] == (
            "Upstream service timeout"
        )


# Test upstream connection failure
def test_agent_connection_error():
    with patch("agent.api.run_agent") as mock_agent:

        mock_agent.side_effect = httpx.ConnectError(
            "Service unavailable"
        )

        response = client.post(
            "/agent",
            json={"message": "Classify this flower"},
        )

        assert response.status_code == 502

        assert response.json()["detail"] == (
            "Upstream service unavailable"
        )


# Test unexpected internal errors
def test_agent_internal_error():
    with patch("agent.api.run_agent") as mock_agent:

        mock_agent.side_effect = RuntimeError(
            "Unexpected internal error"
        )

        response = client.post(
            "/agent",
            json={"message": "Classify this flower"},
        )

        assert response.status_code == 500

        assert response.json()["detail"] == (
            "Agent execution failed"
        )


# Test unknown endpoint
def test_unknown_agent_endpoint():
    response = client.get("/unknown")

    assert response.status_code == 404


# Test incorrect HTTP method
def test_invalid_http_method():
    response = client.get("/agent")

    assert response.status_code == 405
