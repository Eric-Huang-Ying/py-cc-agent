from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any

from pycc_agent.tools.base import BaseTool, ToolContext, ToolResult


class McpError(RuntimeError):
    pass


@dataclass(frozen=True)
class McpServerConfig:
    name: str
    command: list[str]
    cwd: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    timeout: float = 30.0


class StdioMcpClient:
    def __init__(self, config: McpServerConfig):
        self.config = config
        self._proc: subprocess.Popen | None = None
        self._reader: threading.Thread | None = None
        self._responses: queue.Queue[dict[str, Any]] = queue.Queue()
        self._lock = threading.Lock()
        self._next_id = 0
        self._initialized = False

    def initialize(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_started()
            if self._initialized:
                return {}
            result = self._request_locked(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "py-cc-agent", "version": "0.1.0"},
                },
            )
            self._notify_locked("notifications/initialized", {})
            self._initialized = True
            return result

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            self._ensure_started()
            if not self._initialized and method != "initialize":
                self._initialize_locked()
            return self._request_locked(method, params or {})

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        with self._lock:
            self._ensure_started()
            self._notify_locked(method, params or {})

    def list_tools(self) -> list[dict[str, Any]]:
        return list(self.request("tools/list").get("tools", []))

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self.request("tools/call", {"name": name, "arguments": arguments})

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()

    def _initialize_locked(self) -> None:
        result = self._request_locked(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "py-cc-agent", "version": "0.1.0"},
            },
        )
        self._notify_locked("notifications/initialized", {})
        self._initialized = True
        return result

    def _ensure_started(self) -> None:
        if self._proc and self._proc.poll() is None:
            return
        env = {**os.environ, **self.config.env}
        self._proc = subprocess.Popen(
            self.config.command,
            cwd=self.config.cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()

    def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            if not line.strip():
                continue
            try:
                self._responses.put(json.loads(line))
            except json.JSONDecodeError as exc:
                self._responses.put({"error": {"message": f"Invalid JSON-RPC line: {exc}"}})

    def _request_locked(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        request_id = self._next_request_id()
        self._write({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        while True:
            try:
                response = self._responses.get(timeout=self.config.timeout)
            except queue.Empty as exc:
                raise McpError(f"MCP server {self.config.name} timed out waiting for {method}") from exc
            if response.get("id") != request_id:
                continue
            if "error" in response:
                raise McpError(str(response["error"]))
            return response.get("result") or {}

    def _notify_locked(self, method: str, params: dict[str, Any]) -> None:
        self._write({"jsonrpc": "2.0", "method": method, "params": params})

    def _write(self, payload: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
            raise McpError(f"MCP server {self.config.name} is not running")
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

    def _next_request_id(self) -> str:
        self._next_id += 1
        return f"{self.config.name}-{self._next_id}-{uuid.uuid4().hex[:6]}"

    def __del__(self) -> None:
        self.close()


class McpTool(BaseTool):
    def __init__(self, *, server_name: str, tool_def: dict[str, Any], client: StdioMcpClient):
        self.server_name = server_name
        self.client = client
        raw_name = str(tool_def["name"])
        self.remote_name = raw_name
        self.name = f"mcp__{self._safe_name(server_name)}__{self._safe_name(raw_name)}"
        self.description = str(tool_def.get("description") or f"MCP tool {raw_name}")
        self.input_schema = tool_def.get("inputSchema") or tool_def.get("input_schema") or {"type": "object", "properties": {}}
        self.max_result_chars = 30_000

    def run(self, input: dict[str, Any], context: ToolContext) -> ToolResult:
        result = self.client.call_tool(self.remote_name, input)
        content = self._format_result(result)
        return self.truncate_result(
            ToolResult(ok=not bool(result.get("isError")), content=content, metadata={"mcp_result": result}),
            context,
        )

    @staticmethod
    def _safe_name(value: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_-]", "_", value)

    @staticmethod
    def _format_result(result: dict[str, Any]) -> str:
        content = result.get("content")
        if isinstance(content, list):
            chunks = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    chunks.append(str(item.get("text", "")))
                else:
                    chunks.append(json.dumps(item, ensure_ascii=False))
            return "\n".join(chunk for chunk in chunks if chunk)
        if isinstance(content, str):
            return content
        return json.dumps(result, ensure_ascii=False, indent=2)
