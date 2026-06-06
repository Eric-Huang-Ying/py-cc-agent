from __future__ import annotations

from pathlib import Path

from pycc_agent.config import ConfigManager, EnvironmentConfig
from pycc_agent.environments import CommandResult, EnvironmentFactory
from pycc_agent.events import ModelResponse
from pycc_agent.models import ScriptedModelProvider
from pycc_agent.runtime import AgentRuntime
from pycc_agent.runtime.transport import LocalSessionTransport
from pycc_agent.tools import ToolContext
from pycc_agent.tools.builtin import BashTool, EditTool, ReadTool, WriteTool


class FakeRemoteEnvironment:
    name = "ssh"

    def __init__(self):
        self.cwd = "/remote/workspace"
        self.files: dict[str, str] = {}
        self.executed: list[tuple[str, str | None]] = []

    def execute(self, command: str, *, cwd: str | None = None, timeout: int | None = None) -> CommandResult:
        self.executed.append((command, cwd))
        return CommandResult(output="ok", returncode=0)

    def read_file(self, path: str) -> str:
        return self.files[path]

    def write_file(self, path: str, content: str) -> None:
        self.files[path] = content


def test_environment_factory_creates_configured_local_environment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    project = tmp_path / "project"
    project.mkdir()
    env_cwd = tmp_path / "env-cwd"
    env_cwd.mkdir()
    config = ConfigManager.create(project)
    settings = config.load_project_settings()
    settings.default_environment = "dev"
    settings.environments["dev"] = EnvironmentConfig(type="local", cwd=str(env_cwd), timeout=7)

    environment = EnvironmentFactory.create(settings, project_root=project)

    assert str(environment.cwd) == str(env_cwd)
    assert environment.timeout == 7
    assert "dev -> local" in EnvironmentFactory.describe(settings)


def test_remote_file_tools_use_environment_paths_and_cwd(tmp_path: Path) -> None:
    environment = FakeRemoteEnvironment()
    context = ToolContext(
        cwd=tmp_path,
        environment=environment,
        tool_results_dir=tmp_path / "tool-results",
    )

    WriteTool().run({"path": "hello.txt", "content": "hello"}, context)
    read = ReadTool().run({"path": "hello.txt"}, context)
    edit = EditTool().run({"path": "hello.txt", "old": "hello", "new": "hi"}, context)
    bash = BashTool().run({"command": "pwd"}, context)

    assert environment.files["/remote/workspace/hello.txt"] == "hi"
    assert "hello" in read.content
    assert edit.ok
    assert bash.ok
    assert environment.executed == [("pwd", None)]


def test_runtime_uses_configured_environment_and_emits_transport_events(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    settings = config.load_project_settings()
    settings.default_environment = "dev"
    settings.environments["dev"] = EnvironmentConfig(type="local", cwd=str(tmp_path), timeout=5)
    config.save_project_settings(settings)
    transport = LocalSessionTransport()
    runtime = AgentRuntime(
        cwd=tmp_path,
        config=config,
        model=ScriptedModelProvider([ModelResponse(content="done")]),
        transport=transport,
    )

    runtime.run("hello")

    assert runtime.environment.timeout == 5
    assert any(event == "transcript_event" for event, _payload in transport.events)
