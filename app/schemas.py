from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "developer", "tool"]
    content: str


class ChatRequest(BaseModel):
    session_id: str | None = Field(default=None, description="Game session or conversation id")
    player_id: str | None = Field(default=None, description="Player identifier from the game")
    npc_id: str | None = Field(default=None, description="NPC identifier if the chat is tied to an NPC")
    message: str = Field(..., description="Latest user message from the game")
    history: list[ChatMessage] = Field(default_factory=list, description="Recent conversation history")
    system_prompt: str | None = Field(default=None, description="Optional override prompt")
    stream: bool = Field(default=False, description="Return a streaming SSE response when true")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    request_id: str
    session_id: str | None
    player_id: str | None
    npc_id: str | None
    provider: str
    model: str
    reply: str
    raw: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    status: Literal["ok"]
    provider: str
    model: str
