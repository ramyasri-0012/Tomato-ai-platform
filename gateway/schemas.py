"""OpenAI-compatible request/response schemas for the Tomato AI Gateway."""

from typing import Any, Optional, Union
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str
    content: Optional[Union[str, list[dict[str, Any]]]] = None
    name: Optional[str] = None
    tool_calls: Optional[list[dict[str, Any]]] = None
    tool_call_id: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: str = "auto"
    messages: list[ChatMessage]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 512
    stream: Optional[bool] = False
    tools: Optional[list[dict[str, Any]]] = None
    tool_choice: Optional[Union[str, dict[str, Any]]] = None
    response_format: Optional[dict[str, Any]] = None
    # Tomato extensions (optional)
    prompt_id: Optional[str] = None
    prompt_version: Optional[int] = None
    prompt_variables: Optional[dict[str, Any]] = None
    routing_policy: Optional[str] = None


class EvalTeamRequest(BaseModel):
    name: Optional[str] = None
    rpm: Optional[int] = 60
    budget_inr: Optional[float] = None
    budget_tokens: Optional[int] = None
    blocked_topics: Optional[list[str]] = Field(default_factory=list)
    routing_policy: Optional[str] = "cheapest"
