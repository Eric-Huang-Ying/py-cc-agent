from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from jsonschema import validate

from pycc_agent.events import ToolCall
from pycc_agent.tools.base import Tool, ToolContext, ToolResult
from pycc_agent.tools.builtin import (
    AgentTool,
    AskUserTool,
    BashTool,
    DiagnosticsTool,
    DiffTool,
    EditTool,
    EnterPlanModeTool,
    ExitPlanModeTool,
    FileOutlineTool,
    GlobTool,
    GrepTool,
    LSTool,
    MemoryForgetTool,
    MemorySearchTool,
    MemoryWriteTool,
    MultiEditTool,
    PatchTool,
    PowerShellTool,
    ReadTool,
    TaskCancelTool,
    TaskListTool,
    TaskOutputTool,
    TaskResumeTool,
    TodoWriteTool,
    WebFetchTool,
    WriteTool,
)


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] | None = None):
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    @classmethod
    def with_builtins(cls) -> ToolRegistry:
        return cls(
            [
                BashTool(),
                PowerShellTool(),
                ReadTool(),
                LSTool(),
                WriteTool(),
                EditTool(),
                MultiEditTool(),
                PatchTool(),
                DiffTool(),
                DiagnosticsTool(),
                FileOutlineTool(),
                GrepTool(),
                GlobTool(),
                TodoWriteTool(),
                WebFetchTool(),
                MemorySearchTool(),
                MemoryWriteTool(),
                MemoryForgetTool(),
                AskUserTool(),
                AgentTool(),
                TaskListTool(),
                TaskOutputTool(),
                TaskCancelTool(),
                TaskResumeTool(),
                EnterPlanModeTool(),
                ExitPlanModeTool(),
            ]
        )

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        return self._tools[name]

    def all(self) -> list[Tool]:
        return [self._tools[name] for name in sorted(self._tools)]

    def schemas_for_model(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                },
            }
            for tool in self.all()
        ]

    def validate_call(self, call: ToolCall) -> None:
        validate(instance=call.input, schema=self.get(call.name).input_schema)

    def run(self, call: ToolCall, context: ToolContext) -> ToolResult:
        self.validate_call(call)
        return self.get(call.name).run(call.input, context)

    def partition_calls(self, calls: list[ToolCall]) -> list[tuple[bool, list[ToolCall]]]:
        batches: list[tuple[bool, list[ToolCall]]] = []
        for call in calls:
            tool = self.get(call.name)
            readonly = tool.is_readonly(call.input)
            if readonly and batches and batches[-1][0]:
                batches[-1][1].append(call)
            else:
                batches.append((readonly, [call]))
        return batches
