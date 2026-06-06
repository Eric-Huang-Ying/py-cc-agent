from __future__ import annotations

import sys
from pathlib import Path

from pycc_agent.config import ConfigManager
from pycc_agent.environments import LocalEnvironment
from pycc_agent.mcp import McpLoader, McpServerConfig, StdioMcpClient
from pycc_agent.serde import write_yaml
from pycc_agent.tools import ToolContext, ToolRegistry


def _write_fake_mcp_server(path: Path) -> None:
    path.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    if not line.strip():\n"
        "        continue\n"
        "    req = json.loads(line)\n"
        "    if 'id' not in req:\n"
        "        continue\n"
        "    method = req.get('method')\n"
        "    if method == 'initialize':\n"
        "        result = {'protocolVersion': '2024-11-05', 'capabilities': {'tools': {}}}\n"
        "    elif method == 'tools/list':\n"
        "        result = {'tools': [{'name': 'echo-tool', 'description': 'Echo text', 'inputSchema': {'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text']}}]}\n"
        "    elif method == 'tools/call':\n"
        "        args = req.get('params', {}).get('arguments', {})\n"
        "        result = {'content': [{'type': 'text', 'text': args.get('text', '')}]}\n"
        "    else:\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'error': {'message': 'unknown method'}}), flush=True)\n"
        "        continue\n"
        "    print(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': result}), flush=True)\n",
        encoding="utf-8",
    )


def test_stdio_mcp_client_initializes_lists_and_calls_tools(tmp_path: Path) -> None:
    server = tmp_path / "fake_mcp.py"
    _write_fake_mcp_server(server)
    client = StdioMcpClient(McpServerConfig(name="fake", command=[sys.executable, str(server)], timeout=5))

    tools = client.list_tools()
    result = client.call_tool("echo-tool", {"text": "hello"})
    client.close()

    assert tools[0]["name"] == "echo-tool"
    assert result["content"][0]["text"] == "hello"


def test_mcp_loader_registers_stdio_tools_and_tool_wrapper_runs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    server = tmp_path / "fake_mcp.py"
    _write_fake_mcp_server(server)
    write_yaml(
        config.project_paths.mcp,
        {"servers": {"fake": {"command": sys.executable, "args": [str(server)], "timeout": 5}}},
    )
    registry = ToolRegistry()
    loaded = McpLoader(config.project_paths, config.global_paths).load_into(registry)
    tool = registry.get("mcp__fake__echo-tool")
    context = ToolContext(
        cwd=tmp_path,
        environment=LocalEnvironment(cwd=str(tmp_path)),
        tool_results_dir=tmp_path / "tool-results",
    )

    result = tool.run({"text": "hello from loader"}, context)
    tool.client.close()

    assert loaded == ["fake:echo-tool"]
    assert result.ok
    assert result.content == "hello from loader"
