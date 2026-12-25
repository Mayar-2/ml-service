import logging

import httpx
from fastapi import FastAPI, HTTPException

from agent.agent import run_agent
from agent.schemas import AgentRequest, AgentResponse
from agent.guardrails import detect_prompt_injection, redact_pii


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("iris-agent")


app = FastAPI(
    title="Iris Classification AI Agent",
    version="1.0.0"
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/agent", response_model=AgentResponse)
def agent_endpoint(request: AgentRequest):
    """Validate and protect user input before agent execution."""

    message = request.message

    # Block common prompt-injection attempts
    if detect_prompt_injection(message):
        logger.warning("Prompt injection attempt blocked")
        raise HTTPException(
            status_code=400,
            detail="Request rejected by security guardrails"
        )

    # Redact personal information before sending to the LLM
    safe_message = redact_pii(message)

    try:
        return run_agent(safe_message)

    except httpx.TimeoutException:
        logger.exception("Upstream service timeout")
        raise HTTPException(
            status_code=504,
            detail="Upstream service timeout"
        )

    except httpx.HTTPError:
        logger.exception("Upstream service failed")
        raise HTTPException(
            status_code=502,
            detail="Upstream service unavailable"
        )

    except Exception:
        logger.exception("Agent execution failed")
        raise HTTPException(
            status_code=500,
            detail="Agent execution failed"
        )
