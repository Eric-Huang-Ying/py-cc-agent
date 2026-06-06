from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

Role = Literal["system", "user", "assistant", "tool", "event"]


class TranscriptEvent(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    ts: float = Field(default_factory=time.time)
    role: Role
    type: str = "message"
    content: Any = ""
    extra: dict[str, Any] = Field(default_factory=dict)


class ToolCall(BaseModel):
    id: str = Field(default_factory=lambda: f"toolu_{uuid.uuid4().hex[:12]}")
    name: str
    input: dict[str, Any] = Field(default_factory=dict)


class ModelResponse(BaseModel):
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    raw: Any = None
    usage: dict[str, Any] = Field(default_factory=dict)
    cost: float = 0.0


class ModelStreamEvent(BaseModel):
    type: Literal["delta", "stop"]
    content: str = ""
    response: ModelResponse | None = None
    raw: Any = None
