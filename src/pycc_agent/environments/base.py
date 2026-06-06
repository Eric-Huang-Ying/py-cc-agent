from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field


class CommandResult(BaseModel):
    output: str = ""
    returncode: int = 0
    exception_info: str = ""
    metadata: dict[str, str] = Field(default_factory=dict)


class Environment(Protocol):
    name: str

    def execute(self, command: str, *, cwd: str | None = None, timeout: int | None = None) -> CommandResult:
        ...

    def read_file(self, path: str) -> str:
        ...

    def write_file(self, path: str, content: str) -> None:
        ...
