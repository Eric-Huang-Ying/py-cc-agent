from __future__ import annotations

import io
import json
import os
from pathlib import Path

from rich.console import Console
from typer.testing import CliRunner

from pycc_agent import cli
from pycc_agent.cli import app
from pycc_agent.config import ConfigManager, ProviderConfig
from pycc_agent.events import ModelResponse, ToolCall, TranscriptEvent
from pycc_agent.models import ModelProviderError, ScriptedModelProvider
from pycc_agent.sessions import SessionStore


class _FailingModelProvider:
    name = "failing"

    def query(self, _messages, _tools):
        raise ModelProviderError("bad model", category="invalid_request", retryable=False)


def test_print_prompt_json_output_success(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    monkeypatch.setattr(cli, "_provider", lambda _config: ScriptedModelProvider([ModelResponse(content="ok")]))
    runner = CliRunner()

    result = runner.invoke(app, ["-p", "hello", "--cwd", str(tmp_path), "--output", "json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["result"] == "ok"
    assert payload["stopped_reason"] == "completed"


def test_config_create_loads_parent_dotenv_and_overrides_process_env(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    monkeypatch.setenv("DEMO_API_KEY", "stale")
    workspace = tmp_path / "workspace"
    project = workspace / "projects" / "demo"
    project.mkdir(parents=True)
    (workspace / ".env").write_text(
        'DEMO_API_KEY="fresh"\nDEMO_BASE_URL=https://example.test\n',
        encoding="utf-8",
    )

    config = ConfigManager.create(project)

    assert workspace / ".env" in config.env_files
    assert config.env_files[-1] == workspace / ".env"
    assert config.active_provider() is None
    assert os.environ["DEMO_API_KEY"] == "fresh"
    assert os.environ["DEMO_BASE_URL"] == "https://example.test"


def test_print_prompt_json_output_model_error_exits_nonzero(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    monkeypatch.setattr(cli, "_provider", lambda _config: _FailingModelProvider())
    runner = CliRunner()

    result = runner.invoke(app, ["-p", "hello", "--cwd", str(tmp_path), "--output", "json"])

    assert result.exit_code == 1
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["stopped_reason"] == "model_error"


def test_print_prompt_can_resume_selected_session(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    store = SessionStore(config.project_paths.sessions, session_id="known")
    store.append(TranscriptEvent(role="user", content="previous prompt"))
    monkeypatch.setattr(cli, "_provider", lambda _config: ScriptedModelProvider([ModelResponse(content="continued")]))
    runner = CliRunner()

    result = runner.invoke(
        app,
        ["-p", "next prompt", "--resume", "known", "--cwd", str(tmp_path), "--output", "json"],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["session_id"] == "known"
    assert payload["result"] == "continued"
    events = store.load()
    assert any(event.role == "user" and event.content == "previous prompt" for event in events)
    assert any(event.role == "user" and event.content == "next prompt" for event in events)


def test_print_prompt_permission_mode_yolo_allows_writes_without_persisting(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    monkeypatch.setattr(
        cli,
        "_provider",
        lambda _config: ScriptedModelProvider(
            [
                ModelResponse(tool_calls=[ToolCall(name="Write", input={"path": "created.txt", "content": "ok"})]),
                ModelResponse(content="wrote file"),
            ]
        ),
    )
    runner = CliRunner()

    result = runner.invoke(
        app,
        ["-p", "write", "--cwd", str(tmp_path), "--output", "json", "--permission-mode", "yolo"],
    )

    assert result.exit_code == 0
    assert (tmp_path / "created.txt").read_text(encoding="utf-8") == "ok"
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["result"] == "wrote file"
    assert config.load_project_settings().permission_mode == "default"


def test_rich_streaming_transport_renders_status_events() -> None:
    stream = io.StringIO()
    transport = cli.RichStreamingTransport(Console(file=stream, force_terminal=False, highlight=False))

    transport.emit("model_start", {"model": "openai/test", "turn": 1})
    transport.emit(
        "tool_start",
        {"tool_call": {"id": "call_1", "name": "Bash", "input": {"command": "python test.py"}}},
    )
    transport.emit(
        "permission_request",
        {
            "tool_call": {"id": "call_1", "name": "Bash", "input": {"command": "python test.py"}},
            "summary": "python test.py",
            "reason": "Write or state-changing operation",
        },
    )
    transport.emit(
        "tool_progress",
        {
            "tool_call": {"id": "call_1", "name": "Bash"},
            "stage": "permission_decision",
            "decision": "ask",
            "reason": "Write or state-changing operation",
        },
    )
    transport.emit(
        "tool_result",
        {
            "tool_call": {"id": "call_1", "name": "Bash"},
            "result": {
                "ok": False,
                "return_code": 1,
                "content": "SyntaxError: bad file\ntraceback",
                "metadata": {
                    "risk": "unknown",
                    "duration_ms": 42,
                    "files": ["src/app.py"],
                    "additions": 2,
                    "removals": 1,
                    "hunks": ["@@ -1 +1 @@"],
                    "diagnostics": [{"file": "src/app.py"}],
                },
                "truncated": True,
                "artifact_path": "tool-results/Bash.txt",
            },
        },
    )
    transport.emit("compact_start", {})
    transport.emit("compact_finish", {"extra": {"summary_strategy": "provider"}})
    transport.emit("error", {"category": "tool_protocol", "message": "bad order"})
    transport.emit("cancelled", {"phase": "tools"})

    output = stream.getvalue()
    assert "model:" in output
    assert "Bash running" in output
    assert "id=call_1" in output
    assert "command=python test.py" in output
    assert "permission:" in output
    assert "tool progress:" in output
    assert "stage=permission_decision" in output
    assert "decision=ask" in output
    assert "risk=unknown" in output
    assert "duration=42ms" in output
    assert "code=1" in output
    assert "files=src/app.py" in output
    assert "+2 -1" in output
    assert "hunks=1" in output
    assert "diagnostics=1" in output
    assert "error=SyntaxError: bad file" in output
    assert "artifact=tool-results/Bash.txt" in output
    assert "compact:" in output
    assert "tool_protocol" in output
    assert "cancelled:" in output


def test_resume_command_accepts_session_prefix(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    store = SessionStore(config.project_paths.sessions, session_id="abcdef")
    store.append(TranscriptEvent(role="user", content="resume me"))
    captured = {}
    monkeypatch.setattr(cli, "_provider", lambda _config: ScriptedModelProvider([ModelResponse(content="ok")]))
    monkeypatch.setattr(
        cli,
        "_interactive_loop",
        lambda *, config, runtime: captured.setdefault("runtime", runtime),
    )
    runner = CliRunner()

    result = runner.invoke(app, ["resume", "abc", "--cwd", str(tmp_path)])

    assert result.exit_code == 0
    assert "Resumed session abcdef" in result.stdout
    assert captured["runtime"].session_store.session_id == "abcdef"
    assert any(event.content == "resume me" for event in captured["runtime"].messages)


def test_compact_command_compacts_selected_session(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    store = SessionStore(config.project_paths.sessions, session_id="abcdef")
    store.append(TranscriptEvent(role="user", content="remember this implementation detail"))
    store.append(TranscriptEvent(role="assistant", content="detail noted"))
    monkeypatch.setattr(cli, "_provider", lambda _config: ScriptedModelProvider([ModelResponse(content="compact summary")]))
    runner = CliRunner()

    result = runner.invoke(app, ["compact", "abc", "--cwd", str(tmp_path), "--format", "json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["session_id"] == "abcdef"
    assert payload["summary_strategy"] == "provider"
    events = store.load()
    assert events[-2].type == "compact_boundary"
    assert events[-2].content == "compact summary"
    assert events[-1].type == "compact_recovery"


def test_session_list_includes_last_event_and_cost(tmp_path: Path) -> None:
    store = SessionStore(tmp_path, session_id="known")
    store.update_metadata(cwd="D:\\work", provider="openai", model="gpt-test", environment="local")
    store.append(TranscriptEvent(role="user", content="hello"))
    store.append(TranscriptEvent(role="assistant", content="done", extra={"cost": 0.25}))
    store.update_metadata(stopped_reason="completed", turns=1)

    info = SessionStore.list_sessions(tmp_path)[0]

    assert info.session_id == "known"
    assert info.events == 2
    assert info.cwd == "D:\\work"
    assert info.provider == "openai"
    assert info.model == "gpt-test"
    assert info.environment == "local"
    assert info.stopped_reason == "completed"
    assert info.turns == 1
    assert info.last_role == "assistant"
    assert info.last_content == "done"
    assert info.cost == 0.25


def test_sessions_command_lists_project_sessions(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    store = SessionStore(config.project_paths.sessions, session_id="known")
    store.update_metadata(cwd="D:\\work", provider="openai", model="gpt-test", environment="local")
    store.append(TranscriptEvent(role="user", content="hello"))
    runner = CliRunner()

    result = runner.invoke(app, ["sessions", "--cwd", str(tmp_path)])

    assert result.exit_code == 0
    assert "known" in result.stdout
    assert "hello" in result.stdout


def test_sessions_show_by_prefix_includes_corrupt_event(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    store = SessionStore(config.project_paths.sessions, session_id="abcdef")
    store.append(TranscriptEvent(role="user", content="hello"))
    store.append(TranscriptEvent(role="assistant", content="done"))
    with store.path.open("a", encoding="utf-8") as handle:
        handle.write("{not json}\n")
    runner = CliRunner()

    result = runner.invoke(app, ["sessions", "show", "abc", "--cwd", str(tmp_path)])

    assert result.exit_code == 0
    assert "abcdef" in result.stdout
    assert "user" in result.stdout
    assert "assistant" in result.stdout
    assert "corrupt_transcript_line" in result.stdout
    assert "{not json}" in result.stdout


def test_sessions_show_json_outputs_events(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    store = SessionStore(config.project_paths.sessions, session_id="known")
    store.append(TranscriptEvent(role="tool", type="tool_result", content={"ok": True}))
    runner = CliRunner()

    result = runner.invoke(app, ["sessions", "show", "known", "--cwd", str(tmp_path), "--format", "json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["session_id"] == "known"
    assert payload["events"][0]["role"] == "tool"
    assert payload["events"][0]["content"] == {"ok": True}


def test_sessions_export_markdown_to_file(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    store = SessionStore(config.project_paths.sessions, session_id="known")
    store.append(TranscriptEvent(role="assistant", content="final answer"))
    output = tmp_path / "exports" / "known.md"
    runner = CliRunner()

    result = runner.invoke(
        app,
        ["sessions", "export", "known", "--cwd", str(tmp_path), "--format", "markdown", "--output", str(output)],
    )

    assert result.exit_code == 0
    assert output.exists()
    text = output.read_text(encoding="utf-8")
    assert "# Session known" in text
    assert "final answer" in text


def test_sessions_grep_finds_content_and_respects_filters(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    store = SessionStore(config.project_paths.sessions, session_id="known")
    store.append(TranscriptEvent(role="user", content="needle from user"))
    store.append(TranscriptEvent(role="assistant", content="needle from assistant"))
    runner = CliRunner()

    result = runner.invoke(
        app,
        ["sessions", "grep", "needle", "--cwd", str(tmp_path), "--role", "assistant", "--format", "json"],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert len(payload["matches"]) == 1
    assert payload["matches"][0]["event"]["role"] == "assistant"
    assert payload["matches"][0]["event"]["content"] == "needle from assistant"


def test_sessions_stats_outputs_counts(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    store = SessionStore(config.project_paths.sessions, session_id="known")
    store.append(TranscriptEvent(role="user", content="hello"))
    store.append(TranscriptEvent(role="assistant", type="message", content="done", extra={"cost": 0.5}))
    runner = CliRunner()

    result = runner.invoke(app, ["sessions", "stats", "known", "--cwd", str(tmp_path), "--format", "json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["events"] == 2
    assert payload["roles"] == {"assistant": 1, "user": 1}
    assert payload["types"] == {"message": 2}
    assert payload["cost"] == 0.5


def test_sessions_rename_and_delete_manage_transcript_files(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    store = SessionStore(config.project_paths.sessions, session_id="known")
    store.append(TranscriptEvent(role="user", content="hello"))
    runner = CliRunner()

    renamed = runner.invoke(app, ["sessions", "rename", "known", "renamed", "--cwd", str(tmp_path)])

    assert renamed.exit_code == 0
    assert "known -> renamed" in renamed.stdout
    assert not store.path.exists()
    assert (config.project_paths.sessions / "renamed.jsonl").exists()
    deleted = runner.invoke(app, ["sessions", "delete", "renamed", "--cwd", str(tmp_path), "--yes"])

    assert deleted.exit_code == 0
    assert not (config.project_paths.sessions / "renamed.jsonl").exists()


def test_sessions_ambiguous_prefix_exits_nonzero(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    SessionStore(config.project_paths.sessions, session_id="abc111").append(TranscriptEvent(role="user", content="one"))
    SessionStore(config.project_paths.sessions, session_id="abc222").append(TranscriptEvent(role="user", content="two"))
    runner = CliRunner()

    result = runner.invoke(app, ["sessions", "show", "abc", "--cwd", str(tmp_path)])

    assert result.exit_code == 1
    assert "ambiguous" in result.stdout
    assert "abc111" in result.stdout
    assert "abc222" in result.stdout


def test_sessions_doctor_reports_and_repairs_tool_protocol_issues(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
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
    runner = CliRunner()

    failed = runner.invoke(app, ["sessions", "doctor", "broken", "--cwd", str(tmp_path), "--format", "json"])
    repaired = runner.invoke(
        app,
        ["sessions", "doctor", "broken", "--cwd", str(tmp_path), "--format", "json", "--repair"],
    )

    assert failed.exit_code == 0
    failed_payload = json.loads(failed.stdout)
    assert not failed_payload["ok"]
    assert failed_payload["issues"][0]["type"] == "missing_tool_result"
    repaired_payload = json.loads(repaired.stdout)
    assert repaired_payload["ok"] is True
    assert repaired_payload["repaired"] is True


def test_provider_test_outputs_json_for_success(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    config.upsert_provider(ProviderConfig(name="demo", model="openai/demo"))
    monkeypatch.setattr(
        cli,
        "_provider_from_config",
        lambda provider: ScriptedModelProvider([ModelResponse(content=f"ok {provider.name}")]),
    )
    runner = CliRunner()

    result = runner.invoke(
        app,
        ["config", "provider", "test", "demo", "--cwd", str(tmp_path), "--output", "json"],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True
    assert payload["provider"] == "demo"
    assert payload["model"] == "openai/demo"
    assert payload["content"] == "ok demo"


def test_provider_test_resume_repair_smoke_sends_repaired_tool_result(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    config.upsert_provider(ProviderConfig(name="demo", model="openai/demo"))
    captured = {}

    class CapturingProvider:
        name = "capturing"

        def query(self, messages, _tools):
            captured["messages"] = messages
            return ModelResponse(content="ok repaired")

    monkeypatch.setattr(cli, "_provider_from_config", lambda _provider: CapturingProvider())
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "config",
            "provider",
            "test",
            "demo",
            "--cwd",
            str(tmp_path),
            "--output",
            "json",
            "--resume-repair-smoke",
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["resume_repair_smoke"] is True
    messages = captured["messages"]
    assert any(event.role == "tool" and event.extra.get("metadata", {}).get("repair") for event in messages)
    assert messages[-1].role == "user"


def test_provider_test_outputs_json_for_model_error(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    config.upsert_provider(ProviderConfig(name="demo", model="openai/demo"))
    monkeypatch.setattr(cli, "_provider_from_config", lambda _provider: _FailingModelProvider())
    runner = CliRunner()

    result = runner.invoke(
        app,
        ["config", "provider", "test", "demo", "--cwd", str(tmp_path), "--output", "json"],
    )

    assert result.exit_code == 1
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["ok"] is False
    assert payload["category"] == "invalid_request"
    assert payload["retryable"] is False


def test_provider_deepseek_command_saves_normalized_profile(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-v4-pro")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://deepseek.example/v1")
    runner = CliRunner()

    result = runner.invoke(app, ["config", "provider", "deepseek", "--cwd", str(tmp_path)])
    config = ConfigManager.create(tmp_path)
    active = config.active_provider()

    assert result.exit_code == 0
    assert active is not None
    assert active.name == "deepseekv4pro"
    assert active.model == "openai/deepseek-v4-pro"
    assert active.base_url == "https://deepseek.example/v1"


def test_doctor_reports_d_drive_cache_checks(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    runner = CliRunner()

    result = runner.invoke(app, ["doctor", "--cwd", str(tmp_path)])

    assert result.exit_code == 0
    assert "PIP_CACHE_DIR" in result.stdout
    assert "RUFF_CACHE_DIR" in result.stdout
    assert "C cache scan" in result.stdout
