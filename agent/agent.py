
import json

from agent.llm_client import chat_completion
from agent.prompts import SYSTEM_PROMPT
from agent.tools import IRIS_TOOL, classify_iris
from agent.schemas import AgentResponse


def run_agent(user_message: str) -> AgentResponse:
    """Run the Iris classification AI agent."""

    # Initialize the conversation
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": user_message
        }
    ]

    # Let the LLM decide whether a tool is required
    assistant_message = chat_completion(
        messages=messages,
        tools=[IRIS_TOOL]
    )

    tool_calls = assistant_message.get("tool_calls") or []

    # Handle general questions or missing measurements
    if not tool_calls:
        return AgentResponse(
            answer=assistant_message.get("content") or "",
            tool_used=False
        )

    # Limit tool execution
    if len(tool_calls) != 1:
        raise ValueError("Expected exactly one tool call")

    tool_call = tool_calls[0]
    function = tool_call["function"]

    # Allow only the registered tool
    if function["name"] != "classify_iris":
        raise ValueError("Unsupported tool requested")

    # Parse tool arguments
    arguments = function["arguments"]

    if isinstance(arguments, str):
        arguments = json.loads(arguments)

    # Call the actual Part 1 model
    result = classify_iris(arguments["features"])

    messages.append(assistant_message)

    # Return the tool result to the LLM
    messages.append({
        "role": "tool",
        "tool_call_id": tool_call["id"],
        "content": json.dumps(result)
    })

    # Generate the final explanation
    final_message = chat_completion(messages=messages)

    return AgentResponse(
        answer=final_message.get("content") or "",
        tool_used=True,
        prediction=result["prediction"],
        species=result["species"]
    )
