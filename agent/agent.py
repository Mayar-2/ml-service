import json

from pydantic import ValidationError

from agent.llm_client import chat_completion
from agent.prompts import SYSTEM_PROMPT
from agent.tools import IRIS_TOOL, classify_iris
from agent.schemas import AgentResponse, IrisFeatures


def run_agent(user_message: str) -> AgentResponse:
    """Run the Iris classification AI agent."""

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

    assistant_message = chat_completion(
        messages=messages,
        tools=[IRIS_TOOL]
    )

    tool_calls = assistant_message.get("tool_calls") or []

    if not tool_calls:
        return AgentResponse(
            answer=assistant_message.get("content") or "",
            tool_used=False
        )

    if len(tool_calls) != 1:
        raise ValueError("Expected exactly one tool call")

    tool_call = tool_calls[0]
    function = tool_call["function"]

    if function["name"] != "classify_iris":
        raise ValueError("Unsupported tool requested")

    arguments = function["arguments"]

    if isinstance(arguments, str):
        arguments = json.loads(arguments)

    # Validate tool arguments before calling the Part 1 model
    try:
        validated = IrisFeatures.model_validate(arguments)

    except ValidationError:
        is_arabic = any(
            "\u0600" <= char <= "\u06FF"
            for char in user_message
        )

        if is_arabic:
            answer = (
                "يرجى تزويدي بالقياسات الأربعة كاملة: "
                "طول السبل، عرض السبل، طول البتلة، "
                "وعرض البتلة، جميعها بالسنتيمتر."
            )
        else:
            answer = (
                "Please provide all four measurements: "
                "sepal length, sepal width, petal length, "
                "and petal width, in centimeters."
            )

        return AgentResponse(
            answer=answer,
            tool_used=False
        )

    # Call the actual Part 1 model only after validation
    result = classify_iris(validated.features)

    messages.append(assistant_message)

    messages.append({
        "role": "tool",
        "tool_call_id": tool_call["id"],
        "content": json.dumps(result)
    })

    final_message = chat_completion(messages=messages)

    return AgentResponse(
        answer=final_message.get("content") or "",
        tool_used=True,
        prediction=result["prediction"],
        species=result["species"]
    )
