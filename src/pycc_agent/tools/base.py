from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

from pycc_agent.environments.base import Environment


class ToolResult(BaseModel):
    ok: bool = True
    content: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    truncated: bool = False
    artifact_path: str | None = None
    return_code: int | None = None


@dataclass
class ToolContext:
    cwd: Path
    environment: Environment
    tool_results_dir: Path
    task_manager: Any = None
    spawn_agent: Any = None
    resume_task: Any = None
    ask_user: Any = None
    session_id: str = ""
    task_id: str = ""


class Tool(Protocol):
    name: str
    description: str
    input_schema: dict[str, Any]
    max_result_chars: int

    def is_readonly(self, input: dict[str, Any]) -> bool:
        ...

    def is_destructive(self, input: dict[str, Any]) -> bool:
        ...

    def permission_summary(self, input: dict[str, Any]) -> str:
        ...

    def run(self, input: dict[str, Any], context: ToolContext) -> ToolResult:
        ...


class BaseTool:
    name = ""
    description = ""
    input_schema: dict[str, Any] = {"type": "object", "properties": {}}
    max_result_chars = 30_000

    def is_readonly(self, input: dict[str, Any]) -> bool:
        return False

    def is_destructive(self, input: dict[str, Any]) -> bool:
        return False

    def permission_summary(self, input: dict[str, Any]) -> str:
        return self.name

    def truncate_result(self, result: ToolResult, context: ToolContext) -> ToolResult:
        if len(result.content) <= self.max_result_chars:
            return result
        context.tool_results_dir.mkdir(parents=True, exist_ok=True)
        artifact = context.tool_results_dir / f"{self.name}-{uuid.uuid4().hex[:10]}.txt"
        artifact.write_text(result.content, encoding="utf-8")
        head = result.content[: self.max_result_chars // 2]
        tail = result.content[-self.max_result_chars // 2 :]
        result.content = (
            f"{head}\n\n[... output truncated; full output saved to {artifact} ...]\n\n{tail}"
        )
        result.truncated = True
        result.artifact_path = str(artifact)
        return result
