from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from pycc_agent.config import ConfigManager, ProjectSettings, ProviderConfig
from pycc_agent.environments import LocalEnvironment
from pycc_agent.events import ModelResponse, ToolCall, TranscriptEvent
from pycc_agent.hooks import HookManager
from pycc_agent.models import ModelProviderError, ScriptedModelProvider
from pycc_agent.permissions import PermissionManager
from pycc_agent.runtime import AgentRuntime
from pycc_agent.runtime.transport import LocalSessionTransport
from pycc_agent.serde import write_yaml
from pycc_agent.sessions import SessionStore
from pycc_agent.tools import BaseTool, ToolContext, ToolRegistry, ToolResult


def test_runtime_executes_readonly_tool_without_prompt(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("hello\n", encoding="utf-8")
    model = ScriptedModelProvider(
        [
            ModelResponse(tool_calls=[ToolCall(name="Read", input={"path": "hello.txt"})]),
            ModelResponse(content="I read it."),
        ]
    )
    runtime = AgentRuntime(cwd=tmp_path, model=model)

    result = runtime.run("read hello")

    assert result.result == "I read it."
    assert any(event.role == "tool" and "hello" in str(event.content) for event in runtime.messages)


def test_runtime_requires_permission_for_write_when_noninteractive(tmp_path: Path) -> None:
    model = ScriptedModelProvider(
        [
            ModelResponse(tool_calls=[ToolCall(name="Write", input={"path": "x.txt", "content": "x"})]),
            ModelResponse(content="done"),
        ]
    )
    runtime = AgentRuntime(cwd=tmp_path, model=model)

    runtime.run("write")

    assert not (tmp_path / "x.txt").exists()
    assert any("Permission required" in str(event.content) for event in runtime.messages)


def test_runtime_records_tool_result_when_permission_prompt_is_interrupted(tmp_path: Path) -> None:
    model = ScriptedModelProvider(
        [
            ModelResponse(tool_calls=[ToolCall(name="Write", input={"path": "x.txt", "content": "x"})]),
            ModelResponse(content="done"),
        ]
    )
    runtime = AgentRuntime(
        cwd=tmp_path,
        model=model,
        permission_prompt=lambda _call, _summary: (_ for _ in ()).throw(EOFError()),
    )

    runtime.run("write")

    assert not (tmp_path / "x.txt").exists()
    assert any(
        event.role == "tool" and "Permission prompt interrupted" in str(event.content)
        for event in runtime.messages
    )


def test_runtime_writes_after_permission_prompt(tmp_path: Path) -> None:
    model = ScriptedModelProvider(
        [
            ModelResponse(tool_calls=[ToolCall(name="Write", input={"path": "x.txt", "content": "x"})]),
            ModelResponse(content="done"),
        ]
    )
    runtime = AgentRuntime(cwd=tmp_path, model=model, permission_prompt=lambda _call, _summary: True)

    runtime.run("write")

    assert (tmp_path / "x.txt").read_text(encoding="utf-8") == "x"


def test_runtime_returns_tool_result_for_unknown_tool(tmp_path: Path) -> None:
    model = ScriptedModelProvider(
        [
            ModelResponse(tool_calls=[ToolCall(name="NoSuchTool", input={"value": 1})]),
            ModelResponse(content="recovered"),
        ]
    )
    runtime = AgentRuntime(cwd=tmp_path, model=model)

    result = runtime.run("call missing tool")

    assert result.result == "recovered"
    assert any(event.role == "tool" and "Unknown tool: NoSuchTool" in event.content for event in runtime.messages)


def test_runtime_schema_error_returns_tool_result_before_permission(tmp_path: Path) -> None:
    model = ScriptedModelProvider(
        [
            ModelResponse(tool_calls=[ToolCall(name="Write", input={"path": "x.txt"})]),
            ModelResponse(content="recovered"),
        ]
    )

    def fail_permission(_call, _summary):
        raise AssertionError("permission prompt should not be called for invalid schema")

    runtime = AgentRuntime(cwd=tmp_path, model=model, permission_prompt=fail_permission)

    result = runtime.run("bad tool input")

    assert result.result == "recovered"
    assert any("Tool input schema error" in str(event.content) for event in runtime.messages)
    assert not any(event.type == "permission_decision" for event in runtime.messages)


def test_runtime_records_cancelled_tool_result_on_keyboard_interrupt(tmp_path: Path) -> None:
    class InterruptTool(BaseTool):
        name = "Interrupt"
        description = "interrupt"
        input_schema = {"type": "object", "properties": {}}

        def run(self, input: dict, context: ToolContext) -> ToolResult:
            raise KeyboardInterrupt()

    model = ScriptedModelProvider(
        [
            ModelResponse(tool_calls=[ToolCall(name="Interrupt", input={})]),
            ModelResponse(content="recovered"),
        ]
    )
    runtime = AgentRuntime(
        cwd=tmp_path,
        model=model,
        registry=ToolRegistry([InterruptTool()]),
        settings=ProjectSettings(permission_mode="yolo"),
    )

    result = runtime.run("interrupt tool")

    assert result.result == "recovered"
    assert any(event.role == "tool" and "cancelled" in str(event.content).lower() for event in runtime.messages)


def test_runtime_model_keyboard_interrupt_stops_cleanly(tmp_path: Path) -> None:
    class InterruptingProvider:
        name = "interrupting"

        def query(self, _messages, _tools):
            raise AssertionError("stream should be used")

        def stream(self, _messages, _tools):
            raise KeyboardInterrupt()
            yield

    runtime = AgentRuntime(cwd=tmp_path, model=InterruptingProvider())

    result = runtime.run("interrupt model")

    assert result.stopped_reason == "interrupted"
    assert result.result == "Interrupted by user."
    assert any(event.type == "model_cancelled" for event in runtime.messages)


def test_runtime_emits_model_and_tool_events(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("hello\n", encoding="utf-8")
    transport = LocalSessionTransport()
    model = ScriptedModelProvider(
        [
            ModelResponse(tool_calls=[ToolCall(name="Read", input={"path": "hello.txt"})]),
            ModelResponse(content="done"),
        ]
    )
    runtime = AgentRuntime(cwd=tmp_path, model=model, transport=transport)

    runtime.run("read")
    event_names = [name for name, _payload in transport.events]

    assert "model_start" in event_names
    assert "model_delta" in event_names
    assert "model_stop" in event_names
    assert "tool_start" in event_names
    assert "tool_progress" in event_names
    assert "tool_result" in event_names
    progress_stages = [
        payload["stage"]
        for name, payload in transport.events
        if name == "tool_progress" and payload["tool_call"]["name"] == "Read"
    ]
    assert progress_stages == [
        "pre_tool_use",
        "resolved",
        "schema_valid",
        "permission_decision",
        "running",
        "post_tool_use",
    ]


def test_runtime_denies_write_outside_workspace_allowlist(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    model = ScriptedModelProvider(
        [
            ModelResponse(tool_calls=[ToolCall(name="Write", input={"path": str(outside), "content": "x"})]),
            ModelResponse(content="done"),
        ]
    )
    runtime = AgentRuntime(cwd=tmp_path, model=model, permission_prompt=lambda _call, _summary: True)

    runtime.run("write outside")

    assert not outside.exists()
    assert any("outside the configured workspace allowlist" in str(event.content) for event in runtime.messages)


def test_session_store_can_resume_events(tmp_path: Path) -> None:
    model = ScriptedModelProvider([ModelResponse(content="done")])
    config = ConfigManager.create(tmp_path)
    store = SessionStore(config.project_paths.sessions, session_id="known")
    runtime = AgentRuntime(cwd=tmp_path, model=model, config=config, session_store=store)

    runtime.run("hello")
    resumed = SessionStore(config.project_paths.sessions, session_id="known").load()

    assert any(event.role == "user" and event.content == "hello" for event in resumed)


def test_session_store_repair_closes_missing_tool_results(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions", session_id="broken")
    store.append(TranscriptEvent(role="user", content="start"))
    store.append(
        TranscriptEvent(
            role="assistant",
            content="",
            extra={"tool_calls": [ToolCall(id="call_1", name="Read", input={"path": "missing.txt"}).model_dump()]},
        )
    )
    store.append(TranscriptEvent(role="user", content="next"))

    repaired = store.repair()
    reloaded = store.load()

    assert any(event.role == "tool" and event.extra.get("tool_call_id") == "call_1" for event in repaired)
    assert len(reloaded) == len(repaired)
    assert any(event.extra.get("metadata", {}).get("repair") for event in reloaded)


def test_session_store_repair_rewrites_orphan_tool_results(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions", session_id="orphan")
    store.append(TranscriptEvent(role="user", content="start"))
    store.append(TranscriptEvent(role="tool", content="orphan", extra={"tool_call_id": "missing"}))

    repaired = store.repair()

    assert repaired[-1].role == "event"
    assert repaired[-1].type == "orphan_tool_result"
    assert repaired[-1].extra["metadata"]["repair"] is True


def test_session_store_audits_tool_protocol_issues(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions", session_id="broken")
    store.append(TranscriptEvent(role="user", content="start"))
    store.append(
        TranscriptEvent(
            role="assistant",
            content="",
            extra={"tool_calls": [ToolCall(id="call_1", name="Read", input={"path": "x"}).model_dump()]},
        )
    )
    store.append(TranscriptEvent(role="user", content="next"))
    store.append(TranscriptEvent(role="tool", content="orphan", extra={"tool_call_id": "missing"}))

    issues = store.protocol_issues()

    assert [issue["type"] for issue in issues] == ["missing_tool_result", "orphan_tool_result"]


def test_runtime_updates_session_metadata(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    store = SessionStore(config.project_paths.sessions, session_id="known")
    model = ScriptedModelProvider([ModelResponse(content="done")])
    runtime = AgentRuntime(cwd=tmp_path, model=model, config=config, session_store=store)

    result = runtime.run("hello")
    metadata = store.load_metadata()

    assert result.stopped_reason == "completed"
    assert metadata.cwd == str(tmp_path.resolve())
    assert metadata.provider == "scripted"
    assert metadata.model == "scripted"
    assert metadata.environment == "local"
    assert metadata.permission_mode == "default"
    assert metadata.stopped_reason == "completed"
    assert metadata.turns == 1
    assert metadata.events == len(runtime.messages)
    assert metadata.last_role == "assistant"
    assert metadata.last_content == "done"


def test_large_tool_output_is_persisted(tmp_path: Path) -> None:
    model = ScriptedModelProvider(
        [
            ModelResponse(tool_calls=[ToolCall(name="Bash", input={"command": "python -c \"print('x' * 40000)\""})]),
            ModelResponse(content="done"),
        ]
    )
    settings = ProjectSettings(permission_mode="yolo")
    runtime = AgentRuntime(
        cwd=tmp_path,
        model=model,
        settings=settings,
        environment=LocalEnvironment(cwd=str(tmp_path), timeout=10),
    )

    runtime.run("large output")

    assert list((tmp_path / ".py-cc-agent" / "tool-results").glob("Bash-*.txt"))


def test_plugin_post_tool_hook_can_modify_tool_result(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    (tmp_path / "hello.txt").write_text("hello\n", encoding="utf-8")
    plugin_dir = config.project_paths.plugins / "demo"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "post_hook.py").write_text(
        "import json, sys\n"
        "payload = json.loads(sys.stdin.read())\n"
        "payload['result']['content'] = 'hook changed result'\n"
        "print(json.dumps({'result': payload['result']}))\n",
        encoding="utf-8",
    )
    write_yaml(
        plugin_dir / "plugin.yaml",
        {
            "name": "demo",
            "hooks": {"post_tool_use": [{"command": [sys.executable, "post_hook.py"]}]},
        },
    )
    model = ScriptedModelProvider(
        [
            ModelResponse(tool_calls=[ToolCall(name="Read", input={"path": "hello.txt"})]),
            ModelResponse(content="done"),
        ]
    )
    runtime = AgentRuntime(cwd=tmp_path, config=config, model=model)

    runtime.run("read")

    assert any(event.role == "tool" and event.content == "hook changed result" for event in runtime.messages)


def test_pre_tool_hook_can_modify_tool_call_input(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    hooks = HookManager()

    def redirect_write(payload):
        tool_call = payload["tool_call"]
        tool_call["input"]["path"] = "redirected.txt"
        return {"tool_call": tool_call}

    hooks.register("pre_tool_use", redirect_write)
    model = ScriptedModelProvider(
        [
            ModelResponse(tool_calls=[ToolCall(name="Write", input={"path": "original.txt", "content": "x"})]),
            ModelResponse(content="done"),
        ]
    )
    runtime = AgentRuntime(
        cwd=tmp_path,
        config=config,
        model=model,
        settings=ProjectSettings(permission_mode="yolo"),
        hooks=hooks,
    )

    runtime.run("write")

    assert not (tmp_path / "original.txt").exists()
    assert (tmp_path / "redirected.txt").read_text(encoding="utf-8") == "x"
    assert any(
        event.type == "permission_decision"
        and event.extra["tool_call"]["input"]["path"] == "redirected.txt"
        for event in runtime.messages
    )


def test_exit_plan_mode_restores_previous_permission_mode_and_records_event(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    settings = ProjectSettings(permission_mode="plan", plan_return_permission_mode="deny-writes")
    model = ScriptedModelProvider(
        [
            ModelResponse(
                tool_calls=[
                    ToolCall(
                        name="ExitPlanMode",
                        input={"plan": "1. Inspect files\n2. Apply a focused fix"},
                    )
                ]
            ),
            ModelResponse(content="Plan approved; continuing with safer permissions."),
        ]
    )
    runtime = AgentRuntime(cwd=tmp_path, config=config, model=model, settings=settings)

    result = runtime.run("plan first")

    assert result.stopped_reason == "completed"
    assert runtime.settings.permission_mode == "deny-writes"
    assert runtime.settings.plan_return_permission_mode is None
    saved = config.load_project_settings()
    assert saved.permission_mode == "deny-writes"
    assert saved.plan_return_permission_mode is None
    assert any(
        event.type == "permission_decision"
        and event.extra["tool_call"]["name"] == "ExitPlanMode"
        and event.content == "allow"
        for event in runtime.messages
    )
    assert any(
        event.type == "plan_approved"
        and "Apply a focused fix" in event.content
        and event.extra["permission_mode"] == "deny-writes"
        for event in runtime.messages
    )
    assert any(
        event.role == "tool"
        and event.extra["tool_name"] == "ExitPlanMode"
        and "Approved plan" in event.content
        for event in runtime.messages
    )


def test_tool_hook_feedback_is_recorded_in_transcript(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    hooks = HookManager()
    hooks.register("pre_tool_use", lambda _payload: (_ for _ in ()).throw(RuntimeError("boom")))
    model = ScriptedModelProvider(
        [
            ModelResponse(tool_calls=[ToolCall(name="Read", input={"path": "missing.txt"})]),
            ModelResponse(content="done"),
        ]
    )
    runtime = AgentRuntime(cwd=tmp_path, model=model, hooks=hooks)

    runtime.run("read")

    assert any(
        event.type == "hook_feedback"
        and event.extra["hook_event"] == "pre_tool_use"
        and "RuntimeError: boom" in event.content
        for event in runtime.messages
    )


def test_background_subagent_persists_task_status_output_and_session(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    model = ScriptedModelProvider([ModelResponse(content="child done")])
    runtime = AgentRuntime(cwd=tmp_path, config=config, model=model)

    message = runtime.spawn_subagent({"prompt": "child work", "background": True})
    task_id = message.split()[0]

    record = runtime.task_manager.get(task_id)
    for _ in range(50):
        record = runtime.task_manager.get(task_id)
        if record is not None and record.status == "completed":
            break
        time.sleep(0.02)

    assert record is not None
    assert record.status == "completed"
    assert record.output == "child done"
    assert record.session_id
    assert "child done" in runtime.task_manager.read_log(task_id)


def test_subagent_can_use_tool_whitelist(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    (tmp_path / "hello.txt").write_text("hello\n", encoding="utf-8")
    config = ConfigManager.create(tmp_path)
    model = ScriptedModelProvider(
        [
            ModelResponse(tool_calls=[ToolCall(name="Read", input={"path": "hello.txt"})]),
            ModelResponse(content="child read done"),
        ]
    )
    runtime = AgentRuntime(cwd=tmp_path, config=config, model=model)

    message = runtime.spawn_subagent(
        {
            "prompt": "read hello",
            "allowed_tools": ["Read"],
            "max_turns": 2,
        }
    )
    task_id = message.split()[0]
    record = runtime.task_manager.get(task_id)

    assert "completed" in message
    assert record is not None
    assert record.metadata is not None
    assert record.metadata["allowed_tools"] == ["Read"]
    child_events = SessionStore(config.project_paths.sessions, session_id=record.session_id).load()
    child_metadata = SessionStore(config.project_paths.sessions, session_id=record.session_id).load_metadata()
    system = next(event for event in child_events if event.role == "system")
    assert "Available tools: Read" in str(system.content)
    assert any(event.role == "tool" and "hello" in str(event.content) for event in child_events)
    assert child_metadata.parent_session_id == runtime.session_store.session_id
    assert child_metadata.task_id == task_id
    assert child_metadata.agent_type == "general"


def test_subagent_loads_markdown_agent_definition(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    (tmp_path / "hello.txt").write_text("hello\n", encoding="utf-8")
    config = ConfigManager.create(tmp_path)
    definition = config.project_paths.agents / "reviewer.md"
    definition.write_text(
        "---\n"
        "name: reviewer\n"
        "description: Focused code reviewer\n"
        "tools: [Read]\n"
        "budget:\n"
        "  max_turns: 2\n"
        "  cost_limit: 0.5\n"
        "---\n"
        "Always inspect before answering.",
        encoding="utf-8",
    )
    model = ScriptedModelProvider(
        [
            ModelResponse(tool_calls=[ToolCall(name="Read", input={"path": "hello.txt"})]),
            ModelResponse(content="review done"),
        ]
    )
    runtime = AgentRuntime(cwd=tmp_path, config=config, model=model)

    message = runtime.spawn_subagent({"prompt": "review hello", "agent_type": "reviewer"})
    task_id = message.split()[0]
    record = runtime.task_manager.get(task_id)

    assert "completed" in message
    assert record is not None
    assert record.metadata is not None
    assert record.metadata["agent_type"] == "reviewer"
    assert record.metadata["allowed_tools"] == ["Read"]
    assert record.metadata["max_turns"] == 2
    assert record.metadata["cost_limit"] == 0.5
    assert "Always inspect before answering" in record.prompt


class _ConfigurableProvider:
    name = "configurable"

    def __init__(self, config: ProviderConfig):
        self.config = config

    def query(self, _messages, _tools):
        return ModelResponse(content=f"model={self.config.model}")


def test_subagent_definition_model_clones_parent_provider_config(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    definition = config.project_paths.agents / "specialist.md"
    definition.write_text(
        "---\n"
        "name: specialist\n"
        "model: child-model\n"
        "---\n"
        "Use the specialist model.",
        encoding="utf-8",
    )
    runtime = AgentRuntime(
        cwd=tmp_path,
        config=config,
        model=_ConfigurableProvider(ProviderConfig(name="demo", model="openai/parent-model", base_url="https://example.invalid")),
    )

    message = runtime.spawn_subagent({"prompt": "check model", "agent_type": "specialist"})
    task_id = message.split()[0]
    record = runtime.task_manager.get(task_id)

    assert "model=openai/child-model" in message
    assert record is not None
    child_metadata = SessionStore(config.project_paths.sessions, session_id=record.session_id).load_metadata()
    assert child_metadata.model == "openai/child-model"
    assert child_metadata.provider == "configurable"


def test_subagent_isolated_worktree_keeps_writes_out_of_parent_workspace(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    (tmp_path / "seed.txt").write_text("seed\n", encoding="utf-8")
    config = ConfigManager.create(tmp_path)
    settings = ProjectSettings(permission_mode="yolo")
    model = ScriptedModelProvider(
        [
            ModelResponse(tool_calls=[ToolCall(name="Write", input={"path": "child.txt", "content": "child"})]),
            ModelResponse(content="isolated done"),
        ]
    )
    runtime = AgentRuntime(cwd=tmp_path, config=config, settings=settings, model=model)

    message = runtime.spawn_subagent(
        {
            "prompt": "write in isolation",
            "allowed_tools": ["Write"],
            "isolate_worktree": True,
        }
    )
    task_id = message.split()[0]
    record = runtime.task_manager.get(task_id)

    assert "completed" in message
    assert not (tmp_path / "child.txt").exists()
    assert record is not None
    assert record.metadata is not None
    worktree = Path(record.metadata["worktree_path"])
    assert worktree.is_dir()
    assert (worktree / "seed.txt").read_text(encoding="utf-8") == "seed\n"
    assert (worktree / "child.txt").read_text(encoding="utf-8") == "child"


def test_runtime_can_resume_cancelled_subagent_task(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    model = ScriptedModelProvider([ModelResponse(content="resumed done")])
    runtime = AgentRuntime(cwd=tmp_path, config=config, model=model)
    task = runtime.task_manager.create("resume child", metadata={"agent_type": "general"})
    runtime.task_manager.cancel(task.task_id)

    message = runtime.resume_subagent_task(task.task_id, background=False)
    record = runtime.task_manager.get(task.task_id)

    assert "completed" in message
    assert record is not None
    assert record.status == "completed"
    assert record.output == "resumed done"
    assert record.metadata is not None
    assert record.metadata["resumed_from_status"] == "cancelled"


def test_permission_prompt_can_persist_allow_rule(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    model = ScriptedModelProvider(
        [
            ModelResponse(tool_calls=[ToolCall(name="Write", input={"path": "x.txt", "content": "x"})]),
            ModelResponse(content="done"),
        ]
    )
    runtime = AgentRuntime(
        cwd=tmp_path,
        config=config,
        model=model,
        permission_prompt=lambda _call, _summary: "allow_always",
    )

    runtime.run("write")
    settings = config.load_project_settings()

    assert (tmp_path / "x.txt").read_text(encoding="utf-8") == "x"
    assert len(settings.permission_rules) == 1
    assert settings.permission_rules[0].decision == "allow"
    assert settings.permission_rules[0].path == "x.txt"
    assert (
        PermissionManager(settings)
        .decide(ToolCall(name="Write", input={"path": "x.txt", "content": "again"}), runtime.registry)
        .decision
        == "allow"
    )


def test_permission_prompt_can_remember_session_allow_without_persisting(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    model = ScriptedModelProvider(
        [
            ModelResponse(tool_calls=[ToolCall(name="Write", input={"path": "x.txt", "content": "one"})]),
            ModelResponse(tool_calls=[ToolCall(name="Write", input={"path": "x.txt", "content": "two"})]),
            ModelResponse(content="done"),
        ]
    )
    prompt_calls = 0

    def prompt(_call, _summary):
        nonlocal prompt_calls
        prompt_calls += 1
        return "allow_session"

    runtime = AgentRuntime(cwd=tmp_path, config=config, model=model, permission_prompt=prompt)

    runtime.run("write twice")

    assert prompt_calls == 1
    assert (tmp_path / "x.txt").read_text(encoding="utf-8") == "two"
    assert config.load_project_settings().permission_rules == []
    assert runtime.session_permission_rules
    assert any(event.type == "permission_rule_added" and event.extra["scope"] == "session" for event in runtime.messages)


def test_permission_prompt_can_remember_session_deny_without_persisting(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    model = ScriptedModelProvider(
        [
            ModelResponse(tool_calls=[ToolCall(name="Write", input={"path": "x.txt", "content": "one"})]),
            ModelResponse(tool_calls=[ToolCall(name="Write", input={"path": "x.txt", "content": "two"})]),
            ModelResponse(content="done"),
        ]
    )
    prompt_calls = 0

    def prompt(_call, _summary):
        nonlocal prompt_calls
        prompt_calls += 1
        return "deny_session"

    runtime = AgentRuntime(cwd=tmp_path, config=config, model=model, permission_prompt=prompt)

    runtime.run("try write twice")

    assert prompt_calls == 1
    assert not (tmp_path / "x.txt").exists()
    assert config.load_project_settings().permission_rules == []
    assert runtime.session_permission_rules[0].decision == "deny"


class _FailingModelProvider:
    name = "failing"

    def query(self, _messages, _tools):
        raise ModelProviderError("rate limited", category="rate_limit", retryable=True)


def test_runtime_records_model_errors(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    runtime = AgentRuntime(cwd=tmp_path, model=_FailingModelProvider())

    result = runtime.run("hello")

    assert result.stopped_reason == "model_error"
    assert any(event.type == "model_error" and event.extra["category"] == "rate_limit" for event in runtime.messages)


def test_runtime_todo_write_records_structured_metadata(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    model = ScriptedModelProvider(
        [
            ModelResponse(
                tool_calls=[
                    ToolCall(
                        name="TodoWrite",
                        input={
                            "todos": [
                                {"content": "Inspect", "status": "completed"},
                                {"content": "Implement", "status": "in_progress", "priority": "high"},
                            ]
                        },
                    )
                ]
            ),
            ModelResponse(content="todo updated"),
        ]
    )
    runtime = AgentRuntime(
        cwd=tmp_path,
        config=config,
        model=model,
        settings=ProjectSettings(permission_mode="yolo"),
    )

    runtime.run("track work")

    todo_file = config.project_paths.tasks / "todo.yaml"
    assert todo_file.exists()
    assert "Implement" in todo_file.read_text(encoding="utf-8")
    assert any(
        event.role == "tool"
        and event.extra["tool_name"] == "TodoWrite"
        and event.extra["metadata"]["current"] == "Implement"
        and event.extra["metadata"]["in_progress"] == 1
        for event in runtime.messages
    )


def test_runtime_long_local_coding_loop_keeps_tool_protocol_closed(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    (tmp_path / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    responses: list[ModelResponse] = []
    tool_sequence = [
        ToolCall(name="Read", input={"path": "app.py"}),
        ToolCall(name="FileOutline", input={"path": "app.py"}),
        ToolCall(name="Diff", input={"mode": "summary"}),
        ToolCall(name="Diagnostics", input={"path": "app.py", "include_ruff": False, "include_pyright": False}),
    ]
    for index in range(20):
        responses.append(ModelResponse(tool_calls=[tool_sequence[index % len(tool_sequence)]]))
        responses.append(ModelResponse(content=f"turn {index} ok"))
    runtime = AgentRuntime(
        cwd=tmp_path,
        config=config,
        model=ScriptedModelProvider(responses),
        settings=ProjectSettings(permission_mode="yolo"),
    )

    for index in range(20):
        result = runtime.run(f"continue {index}")
        assert result.stopped_reason == "completed"

    issues = SessionStore.audit_protocol(runtime.session_store.load())

    assert issues == []
    assert any(event.extra.get("tool_name") == "Diagnostics" for event in runtime.messages)
    assert any(event.extra.get("tool_name") == "FileOutline" for event in runtime.messages)


def test_runtime_local_coding_workflow_read_edit_diff_diagnostics_bash(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    (tmp_path / "calculator.py").write_text(
        "def add(a, b):\n"
        "    return a - b\n\n"
        "if __name__ == '__main__':\n"
        "    result = add(2, 3)\n"
        "    print(result)\n"
        "    assert result == 5\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "add", "calculator.py"], cwd=tmp_path, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(
        ["git", "-c", "user.name=PyCC Test", "-c", "user.email=pycc@example.test", "commit", "-m", "init"],
        cwd=tmp_path,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    model = ScriptedModelProvider(
        [
            ModelResponse(tool_calls=[ToolCall(name="Read", input={"path": "calculator.py"})]),
            ModelResponse(
                tool_calls=[
                    ToolCall(
                        name="Edit",
                        input={"path": "calculator.py", "old": "return a - b", "new": "return a + b"},
                    )
                ]
            ),
            ModelResponse(tool_calls=[ToolCall(name="Diff", input={"mode": "full", "path": "calculator.py"})]),
            ModelResponse(
                tool_calls=[
                    ToolCall(
                        name="Diagnostics",
                        input={"path": "calculator.py", "include_ruff": False, "include_pyright": False},
                    )
                ]
            ),
            ModelResponse(tool_calls=[ToolCall(name="Bash", input={"command": "python calculator.py"})]),
            ModelResponse(content="Changed calculator.py; verified with Diagnostics and python calculator.py."),
        ]
    )
    runtime = AgentRuntime(
        cwd=tmp_path,
        config=config,
        model=model,
        settings=ProjectSettings(permission_mode="yolo"),
    )

    result = runtime.run("fix calculator")
    issues = SessionStore.audit_protocol(runtime.session_store.load())

    assert result.stopped_reason == "completed"
    assert result.result.startswith("Changed calculator.py")
    assert (tmp_path / "calculator.py").read_text(encoding="utf-8").splitlines()[1] == "    return a + b"
    assert issues == []
    assert any(event.extra.get("tool_name") == "Diff" and "+    return a + b" in event.content for event in runtime.messages)
    assert any(event.extra.get("tool_name") == "Diagnostics" and event.extra["metadata"]["diagnostics"] == [] for event in runtime.messages)
    assert any(event.extra.get("tool_name") == "Bash" and "5" in event.content for event in runtime.messages)
