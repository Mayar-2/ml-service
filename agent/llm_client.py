
import os

import httpx


# LLM Gateway configuration
LLM_URL = os.getenv(
    "LLM_URL",
    "http://127.0.0.1:8001"
).rstrip("/")

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "qwen2.5:3b"
)


def chat_completion(
    messages: list[dict],
    tools: list[dict] | None = None
) -> dict:
    """Send a chat request to the LLM Gateway."""

    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "stream": False,
        "temperature": 0,
        "max_tokens": 512
    }

    # Enable tool calling when tools are provided
    if tools:
        payload["tools"] = tools

    # Send the request through the monitored gateway
    response = httpx.post(
        f"{LLM_URL}/v1/chat/completions",
        json=payload,
        timeout=180.0
    )

    # Check for HTTP errors
    response.raise_for_status()

    data = response.json()

    return data["choices"][0]["message"]
