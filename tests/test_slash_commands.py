from __future__ import annotations

import sys
from pathlib import Path

from pycc_agent.commands import SlashCommandDispatcher
from pycc_agent.config import ConfigManager, EnvironmentConfig, ProjectSettings, ProviderConfig
from pycc_agent.events import ModelResponse, ToolCall, TranscriptEvent
from pycc_agent.models import ScriptedModelProvider
from pycc_agent.runtime import AgentRuntime
from pycc_agent.serde import write_yaml
from pycc_agent.sessions import SessionStore
from pycc_agent.tools import ToolContext


def _runtime(tmp_path: Path, monkeypatch) -> tuple[ConfigManager, AgentRuntime]:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global"))
    config = ConfigManager.create(tmp_path)
    runtime = AgentRuntime(
        cwd=tmp_path,
        config=config,
        model=ScriptedModelProvider([ModelResponse(content="ok")]),
    )
    return config, runtime


def _dispatcher(config: ConfigManager, runtime: AgentRuntime) -> SlashCommandDispatcher:
    return SlashCommandDispatcher(
        config=config,
        runtime=runtime,
        model_factory=lambda _config: ScriptedModelProvider([ModelResponse(content="ok")]),
    )


def test_permissions_command_updates_runtime_and_project_settings(tmp_path: Path, monkeypatch) -> None:
    config, runtime = _runtime(tmp_path, monkeypatch)
    dispatcher = _dispatcher(config, runtime)

    result = dispatcher.dispatch("/permissions yolo")

    assert result.handled
    assert "Permission mode: yolo" in result.message
    assert runtime.settings.permission_mode == "yolo"
    assert config.load_project_settings().permission_mode == "yolo"


def test_permissions_plan_records_and_clears_return_mode(tmp_path: Path, monkeypatch) -> None:
    config, runtime = _runtime(tmp_path, monkeypatch)
    config.save_project_settings(ProjectSettings(permission_mode="yolo"))
    runtime.update_settings(config.load_project_settings())
    dispatcher = _dispatcher(config, runtime)

    plan = dispatcher.dispatch("/permissions plan")
    shown = dispatcher.dispatch("/permissions")
    restored = dispatcher.dispatch("/permissions default")
    saved = config.load_project_settings()

    assert plan.handled
    assert plan.message == "Permission mode: plan"
    assert "plan_return_permission_mode=yolo" in shown.message
    assert restored.handled
    assert runtime.settings.permission_mode == "default"
    assert runtime.settings.plan_return_permission_mode is None
    assert saved.permission_mode == "default"
    assert saved.plan_return_permission_mode is None


def test_listing_commands_render_project_control_plane(tmp_path: Path, monkeypatch) -> None:
    config, runtime = _runtime(tmp_path, monkeypatch)
    (config.project_paths.skills / "python").mkdir(parents=True)
    (config.project_paths.skills / "python" / "SKILL.md").write_text("Use pytest.", encoding="utf-8")
    (config.project_paths.plugins / "demo").mkdir(parents=True)
    (config.project_paths.plugins / "demo" / "plugin.yaml").write_text("name: demo\n", encoding="utf-8")
    (config.project_paths.memory / "notes.md").write_text("Remember this.", encoding="utf-8")
    config.project_paths.agents.mkdir(parents=True, exist_ok=True)
    (config.project_paths.agents / "reviewer.md").write_text(
        "---\nname: reviewer\ndescription: Review code\ntools: [Read]\n---\nInspect carefully.",
        encoding="utf-8",
    )
    task = runtime.task_manager.create("inspect code")
    dispatcher = _dispatcher(config, runtime)

    assert "python" in dispatcher.dispatch("/skills").message
    assert "demo" in dispatcher.dispatch("/plugins").message
    assert "notes.md" in dispatcher.dispatch("/memory").message
    assert "reviewer" in dispatcher.dispatch("/agents").message
    assert "Read" in dispatcher.dispatch("/agents").message
    assert task.task_id in dispatcher.dispatch("/tasks").message


def test_todos_command_renders_and_clears_project_todos(tmp_path: Path, monkeypatch) -> None:
    config, runtime = _runtime(tmp_path, monkeypatch)
    runtime.registry.get("TodoWrite").run(
        {
            "todos": [
                {"content": "Inspect", "status": "completed"},
                {"content": "Implement", "status": "in_progress", "priority": "high"},
            ]
        },
        ToolContext(
            cwd=tmp_path,
            environment=runtime.environment,
            tool_results_dir=config.project_paths.tool_results,
            session_id=runtime.session_store.session_id,
        ),
    )
    dispatcher = _dispatcher(config, runtime)

    shown = dispatcher.dispatch("/todos")
    cleared = dispatcher.dispatch("/todos clear")
    empty = dispatcher.dispatch("/todo")

    assert "Implement" in shown.message
    assert "in_progress" in shown.message
    assert "Cleared todos" in cleared.message
    assert empty.message == "No todos."


def test_rewind_command_rewrites_current_session(tmp_path: Path, monkeypatch) -> None:
    config, runtime = _runtime(tmp_path, monkeypatch)
    runtime.run("hello")
    before = len(runtime.messages)
    dispatcher = _dispatcher(config, runtime)

    result = dispatcher.dispatch("/rewind")

    assert result.handled
    assert len(runtime.messages) < before
    assert not any(event.role == "user" and event.content == "hello" for event in runtime.messages)
    assert any(event.type == "rewind" for event in runtime.session_store.load())


def test_resume_command_replaces_runtime_with_requested_session(tmp_path: Path, monkeypatch) -> None:
    config, runtime = _runtime(tmp_path, monkeypatch)
    store = SessionStore(config.project_paths.sessions, session_id="known")
    store.append(TranscriptEvent(role="user", content="from known session"))
    dispatcher = _dispatcher(config, runtime)

    result = dispatcher.dispatch("/resume known")

    assert result.handled
    assert result.runtime is not None
    assert result.runtime.session_store.session_id == "known"
    assert any(event.content == "from known session" for event in result.runtime.messages)


def test_sessions_command_renders_session_metadata(tmp_path: Path, monkeypatch) -> None:
    config, runtime = _runtime(tmp_path, monkeypatch)
    store = SessionStore(config.project_paths.sessions, session_id="known")
    store.update_metadata(
        cwd=str(tmp_path),
        provider="openai",
        model="gpt-test",
        environment="local",
        stopped_reason="completed",
    )
    store.append(TranscriptEvent(role="assistant", content="done"))
    dispatcher = _dispatcher(config, runtime)

    result = dispatcher.dispatch("/sessions")

    assert result.handled
    assert "known" in result.message
    assert "model=openai/gpt-test" in result.message
    assert "env=local" in result.message
    assert "stopped=completed" in result.message
    assert str(tmp_path) in result.message


def test_sessions_subcommands_show_grep_stats_export_rename_delete(tmp_path: Path, monkeypatch) -> None:
    config, runtime = _runtime(tmp_path, monkeypatch)
    store = SessionStore(config.project_paths.sessions, session_id="known")
    store.append(TranscriptEvent(role="user", content="needle from user"))
    store.append(TranscriptEvent(role="assistant", content="done"))
    dispatcher = _dispatcher(config, runtime)
    output = tmp_path / "session.md"

    show = dispatcher.dispatch("/sessions show known")
    grep = dispatcher.dispatch("/sessions grep needle role=user")
    stats = dispatcher.dispatch("/sessions stats known")
    exported = dispatcher.dispatch(f"/sessions export known format=markdown output={output}")
    renamed = dispatcher.dispatch("/sessions rename known renamed")
    deleted_without_yes = dispatcher.dispatch("/sessions delete renamed")
    deleted = dispatcher.dispatch("/sessions delete renamed --yes")

    assert "needle from user" in show.message
    assert "known #1 user/message" in grep.message
    assert "roles=" in stats.message
    assert output.exists()
    assert "Exported session known" in exported.message
    assert "Renamed session known -> renamed" in renamed.message
    assert "Refusing to delete" in deleted_without_yes.message
    assert "Deleted session renamed" in deleted.message
    assert not (config.project_paths.sessions / "renamed.jsonl").exists()


def test_sessions_doctor_slash_reports_and_repairs_tool_protocol_issues(tmp_path: Path, monkeypatch) -> None:
    config, runtime = _runtime(tmp_path, monkeypatch)
    store = SessionStore(config.project_paths.sessions, session_id="broken")
    store.append(TranscriptEvent(role="user", content="start"))
    store.append(
        TranscriptEvent(
            role="assistant",
            content="",
            extra={"tool_calls": [ToolCall(id="call_1", name="Read", input={"path": "x"}).model_dump()]},
        )
    )
    store.append(TranscriptEvent(role="user", content="next"))
    dispatcher = _dispatcher(config, runtime)

    failed = dispatcher.dispatch("/sessions doctor broken")
    repaired = dispatcher.dispatch("/sessions doctor broken --repair")

    assert "missing_tool_result" in failed.message
    assert "no tool protocol issues" in repaired.message


def test_plugin_command_runs_as_slash_command(tmp_path: Path, monkeypatch) -> None:
    config, runtime = _runtime(tmp_path, monkeypatch)
    plugin_dir = config.project_paths.plugins / "demo"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "hello.py").write_text(
        "import json, sys\n"
        "payload = json.loads(sys.stdin.read())\n"
        "print(json.dumps({'message': 'hello ' + ' '.join(payload['args'])}))\n",
        encoding="utf-8",
    )
    write_yaml(
        plugin_dir / "plugin.yaml",
        {
            "name": "demo",
            "commands": {
                "hello": {
                    "command": [sys.executable, "hello.py"],
                }
            },
        },
    )
    dispatcher = _dispatcher(config, runtime)

    result = dispatcher.dispatch("/hello pycc")

    assert result.handled
    assert result.message == "hello pycc"
    assert "/hello" in dispatcher.dispatch("/help").message


def test_tasks_command_outputs_and_cancels_tasks(tmp_path: Path, monkeypatch) -> None:
    config, runtime = _runtime(tmp_path, monkeypatch)
    completed = runtime.task_manager.create("done work")
    runtime.task_manager.set_status(completed.task_id, "completed", output="done output\n" + "x" * 1300)
    queued = runtime.task_manager.create("queued work")
    dispatcher = _dispatcher(config, runtime)

    output = dispatcher.dispatch(f"/tasks output {completed.task_id}")
    output_summary = dispatcher.dispatch(f"/tasks output {completed.task_id} --summary")
    summary = dispatcher.dispatch(f"/tasks summary {completed.task_id}")
    shown = dispatcher.dispatch(f"/tasks show {completed.task_id}")
    cancel = dispatcher.dispatch(f"/tasks cancel {queued.task_id}")

    assert output.message.startswith("done output")
    assert "[... task output truncated ...]" in output_summary.message
    assert completed.task_id in summary.message
    assert completed.task_id in shown.message
    assert "Cancellation requested" in cancel.message
    queued_record = runtime.task_manager.get(queued.task_id)
    assert queued_record is not None
    assert queued_record.status == "cancelled"


def test_tasks_command_resumes_task_in_foreground(tmp_path: Path, monkeypatch) -> None:
    config, runtime = _runtime(tmp_path, monkeypatch)
    task = runtime.task_manager.create("resume work")
    runtime.task_manager.cancel(task.task_id)
    dispatcher = _dispatcher(config, runtime)

    result = dispatcher.dispatch(f"/tasks resume {task.task_id} --foreground")
    record = runtime.task_manager.get(task.task_id)

    assert "completed" in result.message
    assert record is not None
    assert record.status == "completed"
    assert record.output == "ok"


def test_environment_command_switches_runtime_environment(tmp_path: Path, monkeypatch) -> None:
    config, runtime = _runtime(tmp_path, monkeypatch)
    env_cwd = tmp_path / "env-cwd"
    env_cwd.mkdir()
    settings = config.load_project_settings()
    settings.environments["dev"] = EnvironmentConfig(type="local", cwd=str(env_cwd), timeout=9)
    config.save_project_settings(settings)
    dispatcher = _dispatcher(config, runtime)

    result = dispatcher.dispatch("/environment dev")

    assert result.handled
    assert "dev -> local" in result.message
    assert config.load_project_settings().default_environment == "dev"
    assert str(runtime.environment.cwd) == str(env_cwd)
    assert runtime.environment.timeout == 9


def test_permissions_command_adds_and_clears_structured_rules(tmp_path: Path, monkeypatch) -> None:
    config, runtime = _runtime(tmp_path, monkeypatch)
    dispatcher = _dispatcher(config, runtime)

    added = dispatcher.dispatch("/permissions allow Write path=docs/*.md")
    shown = dispatcher.dispatch("/permissions")
    cleared = dispatcher.dispatch("/permissions clear-rules")

    assert added.handled
    assert "docs/*.md" in shown.message
    assert cleared.message == "Cleared permission rules."
    assert config.load_project_settings().permission_rules == []


def test_permissions_command_manages_workspace_dirs(tmp_path: Path, monkeypatch) -> None:
    config, runtime = _runtime(tmp_path, monkeypatch)
    extra = tmp_path / "extra-workspace"
    dispatcher = _dispatcher(config, runtime)

    added = dispatcher.dispatch(f"/permissions add-dir {extra}")
    shown = dispatcher.dispatch("/permissions")
    removed = dispatcher.dispatch(f"/permissions remove-dir {extra}")

    assert "Added workspace dir" in added.message
    assert str(extra.resolve()) in shown.message
    assert "Removed workspace dir" in removed.message
    assert config.load_project_settings().workspace_dirs == []


def test_memory_command_writes_reads_and_deletes_memory(tmp_path: Path, monkeypatch) -> None:
    config, runtime = _runtime(tmp_path, monkeypatch)
    dispatcher = _dispatcher(config, runtime)

    written = dispatcher.dispatch("/memory write notes Remember the local workflow")
    read = dispatcher.dispatch("/memory read notes")
    deleted = dispatcher.dispatch("/memory delete notes")

    assert "Wrote memory" in written.message
    assert "local workflow" in read.message
    assert deleted.message == "Deleted memory: notes"
    assert dispatcher.dispatch("/memory").message == "No project memory files found."


def test_memory_command_search_forget_and_doctor(tmp_path: Path, monkeypatch) -> None:
    config, runtime = _runtime(tmp_path, monkeypatch)
    dispatcher = _dispatcher(config, runtime)

    dispatcher.dispatch("/memory write project pytest-note Remember pytest diagnostics")
    search = dispatcher.dispatch("/memory search pytest")
    doctor = dispatcher.dispatch("/memory doctor")
    forgot = dispatcher.dispatch("/memory forget diagnostics")

    assert "pytest-note" in search.message
    assert "entries=1" in doctor.message
    assert "Forgot memories" in forgot.message


def test_memory_command_supports_typed_memory_and_quick_hash_notes(tmp_path: Path, monkeypatch) -> None:
    config, runtime = _runtime(tmp_path, monkeypatch)
    dispatcher = _dispatcher(config, runtime)

    typed = dispatcher.dispatch("/memory write build type=feedback Prefer focused pytest runs")
    quick = dispatcher.dispatch("# User prefers concise Chinese summaries")
    listed = dispatcher.dispatch("/memory")

    assert "feedback" in typed.message
    assert "user" in quick.message
    assert "feedback/build" in listed.message
    assert "user/User-prefers-concise-Chinese-summaries" in listed.message


def test_init_command_creates_project_instruction_file(tmp_path: Path, monkeypatch) -> None:
    config, runtime = _runtime(tmp_path, monkeypatch)
    dispatcher = _dispatcher(config, runtime)

    created = dispatcher.dispatch("/init")
    exists = dispatcher.dispatch("/init")

    assert "Created" in created.message
    assert (tmp_path / "PYCC.md").exists()
    assert "Already exists" in exists.message


def test_model_command_renders_provider_capabilities(tmp_path: Path, monkeypatch) -> None:
    config, runtime = _runtime(tmp_path, monkeypatch)
    config.upsert_provider(
        ProviderConfig(
            name="fast",
            model="openai/test",
            context_window=128000,
            input_cost_per_million=1.0,
            output_cost_per_million=2.0,
            supports_json_mode=True,
        )
    )
    dispatcher = _dispatcher(config, runtime)

    result = dispatcher.dispatch("/model")

    assert "openai/test" in result.message
    assert "context=128000" in result.message
    assert "json" in result.message
    assert "1/2" in result.message
