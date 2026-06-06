from __future__ import annotations

import re

from pycc_agent.extensions import PluginLoader
from pycc_agent.mcp.stdio import McpServerConfig, McpTool, StdioMcpClient
from pycc_agent.paths import GlobalPaths, ProjectPaths
from pycc_agent.serde import read_yaml
from pycc_agent.tools import ToolRegistry


class McpLoader:
    def __init__(self, project_paths: ProjectPaths, global_paths: GlobalPaths):
        self.project_paths = project_paths
        self.global_paths = global_paths
        self.errors: list[str] = []

    def load_into(self, registry: ToolRegistry) -> list[str]:
        loaded: list[str] = []
        configs = []
        for path in [self.global_paths.mcp, self.project_paths.mcp]:
            data = read_yaml(path, {"servers": {}})
            configs.extend(data.get("servers", {}).items())
        for plugin in PluginLoader(self.project_paths, self.global_paths).load():
            for name, data in plugin.mcp_servers().items():
                configs.append((f"{self._safe_name(plugin.name)}_{self._safe_name(name)}", data))
        for name, data in configs:
            config = self._server_config(name, data)
            if config is None:
                continue
            client = StdioMcpClient(config)
            try:
                for tool_def in client.list_tools():
                    registry.register(McpTool(server_name=name, tool_def=tool_def, client=client))
                    loaded.append(f"{name}:{tool_def.get('name')}")
            except Exception as exc:
                self.errors.append(f"{name}: {type(exc).__name__}: {exc}")
                continue
        return loaded

    def _server_config(self, name: str, data: dict) -> McpServerConfig | None:
        command = data.get("command")
        if not command:
            self.errors.append(f"{name}: missing command")
            return None
        argv = [command] if isinstance(command, str) else [str(part) for part in command]
        argv.extend(str(part) for part in data.get("args", []))
        return McpServerConfig(
            name=name,
            command=argv,
            cwd=data.get("cwd"),
            env={str(k): str(v) for k, v in (data.get("env") or {}).items()},
            timeout=float(data.get("timeout", 30)),
        )

    @staticmethod
    def _safe_name(value: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_]", "_", value)
