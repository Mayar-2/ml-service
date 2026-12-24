
import logging

import httpx
from fastapi import FastAPI, HTTPException

from agent.agent import run_agent
from agent.schemas import AgentRequest, AgentResponse


# Configure application logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("iris-agent")


# Initialize the Agent API
app = FastAPI(
    title="Iris Classification AI Agent",
    version="1.0.0"
)


@app.get("/health")
def health():
    """Check whether the Agent API is running."""
    return {"status": "ok"}


@app.post("/agent", response_model=AgentResponse)
def agent_endpoint(request: AgentRequest):
    """Process a user request through the AI agent."""

    try:
        return run_agent(request.message)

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
