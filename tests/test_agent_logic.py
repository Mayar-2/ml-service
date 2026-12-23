
import json
from unittest.mock import patch

import pytest

from agent.agent import run_agent


FEATURES = [5.1, 3.5, 1.4, 0.2]


def make_tool_call(
    name="classify_iris",
    arguments=None,
):
    if arguments is None:
        arguments = json.dumps(
            {"features": FEATURES}
        )

    return {
        "id": "call_001",
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments,
        },
    }


# General questions must not execute the ML tool
def test_general_question():
    with patch(
        "agent.agent.chat_completion"
    ) as mock_llm, patch(
        "agent.agent.classify_iris"
    ) as mock_tool:

        mock_llm.return_value = {
            "content": "Iris is a classification dataset.",
            "tool_calls": [],
        }

        result = run_agent("What is the Iris dataset?")

        assert result.tool_used is False
        assert result.prediction is None
        assert result.species is None

        mock_tool.assert_not_called()
        mock_llm.assert_called_once()


# Missing measurements must not trigger prediction
def test_missing_measurements():
    with patch(
        "agent.agent.chat_completion"
    ) as mock_llm, patch(
        "agent.agent.classify_iris"
    ) as mock_tool:

        mock_llm.return_value = {
            "content": "Please provide all four measurements.",
            "tool_calls": [],
        }

        result = run_agent("Classify 5.1 and 3.5")

        assert result.tool_used is False
        assert result.prediction is None

        mock_tool.assert_not_called()


# Test JSON string and dictionary tool arguments
@pytest.mark.parametrize(
    "arguments",
    [
        json.dumps({"features": FEATURES}),
        {"features": FEATURES},
    ],
)
def test_successful_tool_call(arguments):
    with patch(
        "agent.agent.chat_completion"
    ) as mock_llm, patch(
        "agent.agent.classify_iris"
    ) as mock_tool:

        mock_llm.side_effect = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    make_tool_call(arguments=arguments)
                ],
            },
            {
                "content": "The flower is Iris Setosa."
            },
        ]

        mock_tool.return_value = {
            "prediction": 0,
            "species": "Iris Setosa",
        }

        result = run_agent(
            "Classify 5.1, 3.5, 1.4, 0.2"
        )

        assert result.tool_used is True
        assert result.prediction == 0
        assert result.species == "Iris Setosa"
        assert result.answer == "The flower is Iris Setosa."

        mock_tool.assert_called_once_with(FEATURES)

        assert mock_llm.call_count == 2

        # Verify that the real tool result is sent to the LLM
        final_messages = mock_llm.call_args.kwargs["messages"]
        tool_message = final_messages[-1]

        assert tool_message["role"] == "tool"
        assert tool_message["tool_call_id"] == "call_001"

        assert json.loads(tool_message["content"]) == {
            "prediction": 0,
            "species": "Iris Setosa",
        }


# Reject unregistered tools
def test_unsupported_tool():
    with patch(
        "agent.agent.chat_completion"
    ) as mock_llm, patch(
        "agent.agent.classify_iris"
    ) as mock_tool:

        mock_llm.return_value = {
            "tool_calls": [
                make_tool_call(name="unknown_tool")
            ]
        }

        with pytest.raises(
            ValueError,
            match="Unsupported tool requested",
        ):
            run_agent("Execute another tool")

        mock_tool.assert_not_called()


# Prevent multiple tool executions
def test_multiple_tool_calls_rejected():
    with patch(
        "agent.agent.chat_completion"
    ) as mock_llm, patch(
        "agent.agent.classify_iris"
    ) as mock_tool:

        mock_llm.return_value = {
            "tool_calls": [
                make_tool_call(),
                make_tool_call(),
            ]
        }

        with pytest.raises(
            ValueError,
            match="Expected exactly one tool call",
        ):
            run_agent("Execute multiple predictions")

        mock_tool.assert_not_called()


# Reject malformed JSON arguments
def test_invalid_tool_arguments():
    with patch(
        "agent.agent.chat_completion"
    ) as mock_llm, patch(
        "agent.agent.classify_iris"
    ) as mock_tool:

        mock_llm.return_value = {
            "tool_calls": [
                make_tool_call(arguments="invalid JSON")
            ]
        }

        with pytest.raises(json.JSONDecodeError):
            run_agent("Classify this flower")

        mock_tool.assert_not_called()
