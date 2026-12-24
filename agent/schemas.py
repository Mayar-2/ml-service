
from pydantic import BaseModel, Field, FiniteFloat


# User request schema
class AgentRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


# Iris classification tool input
class IrisFeatures(BaseModel):
    features: list[FiniteFloat] = Field(
        min_length=4,
        max_length=4
    )


# Agent response schema
class AgentResponse(BaseModel):
    answer: str
    tool_used: bool = False
    prediction: int | None = None
    species: str | None = None
