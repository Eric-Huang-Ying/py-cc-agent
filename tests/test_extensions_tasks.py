from __future__ import annotations

import sys
from pathlib import Path

from pycc_agent.config import ConfigManager
from pycc_agent.extensions import PluginLoader, SkillLoader
from pycc_agent.hooks import HookManager
from pycc_agent.serde import write_yaml
from pycc_agent.tasks import TaskManager


def test_skill_loader_reads_global_and_project_skills(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    (config.global_paths.skills / "global_skill").mkdir(parents=True, exist_ok=True)
    (config.global_paths.skills / "global_skill" / "SKILL.md").write_text("global", encoding="utf-8")
    (config.project_paths.skills / "project_skill").mkdir(parents=True, exist_ok=True)
    (config.project_paths.skills / "project_skill" / "SKILL.md").write_text("project", encoding="utf-8")

    skills = SkillLoader(config.project_paths, config.global_paths).load()

    assert {skill.name for skill in skills} >= {"global_skill", "project_skill"}


def test_plugin_loader_reads_manifests(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    plugin_dir = config.project_paths.plugins / "demo"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text("name: demo\n", encoding="utf-8")

    plugins = PluginLoader(config.project_paths, config.global_paths).load()

    assert any(plugin.name == "demo" for plugin in plugins)


def test_skill_loader_reads_plugin_skills(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    plugin_dir = config.project_paths.plugins / "demo"
    skill_dir = plugin_dir / "skills" / "review"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("Review carefully.", encoding="utf-8")
    write_yaml(plugin_dir / "plugin.yaml", {"name": "demo"})

    skills = SkillLoader(config.project_paths, config.global_paths).load()

    assert any(skill.name == "demo:review" and "Review carefully" in skill.body for skill in skills)


def test_plugin_hooks_execute_with_json_payload(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    plugin_dir = config.project_paths.plugins / "demo"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "hook.py").write_text(
        "import json, pathlib, sys\n"
        "payload = json.loads(sys.stdin.read())\n"
        "pathlib.Path('seen.txt').write_text(payload['session_id'], encoding='utf-8')\n"
        "print(json.dumps({'plugin_hook': 'ok'}))\n",
        encoding="utf-8",
    )
    write_yaml(
        plugin_dir / "plugin.yaml",
        {
            "name": "demo",
            "hooks": {"session_start": [{"command": [sys.executable, "hook.py"]}]},
        },
    )
    hooks = HookManager.with_plugins(config.project_paths, config.global_paths)

    result = hooks.emit("session_start", {"session_id": "abc"})

    assert result["plugin_hook"] == "ok"
    assert (plugin_dir / "seen.txt").read_text(encoding="utf-8") == "abc"


def test_hook_manager_merges_feedback_from_multiple_hooks() -> None:
    hooks = HookManager()
    hooks.register("pre_tool_use", lambda _payload: {"hook_errors": ["first"]})
    hooks.register(
        "pre_tool_use",
        lambda _payload: {"hook_errors": ["second"], "hook_warnings": ["careful"]},
    )

    result = hooks.emit("pre_tool_use", {"tool_call": {"name": "Read"}})

    assert result["hook_errors"] == ["first", "second"]
    assert result["hook_warnings"] == ["careful"]


def test_task_manager_persists_tasks(tmp_path: Path) -> None:
    manager = TaskManager(tmp_path)
    record = manager.create("do work")

    rendered = manager.render_tasks()

    assert record.task_id in rendered
    assert "total=1" in rendered
    assert "queued=1" in rendered
    assert manager.read_output(record.task_id) == ""


def test_task_manager_logs_and_cancels_tasks(tmp_path: Path) -> None:
    manager = TaskManager(tmp_path)
    record = manager.create("do work")

    manager.append_log(record.task_id, "started")
    cancelled = manager.cancel(record.task_id)

    loaded = manager.get(record.task_id)
    assert cancelled
    assert loaded is not None
    assert loaded.status == "cancelled"
    assert "started" in manager.read_log(record.task_id)
    assert "Cancellation requested" in manager.read_output(record.task_id)


def test_task_manager_stores_and_renders_output_summary(tmp_path: Path) -> None:
    manager = TaskManager(tmp_path)
    record = manager.create("summarize this task", metadata={"agent_type": "review", "worktree_path": "worktrees/task"})
    long_output = "head\n" + ("x" * 1500) + "\ntail"

    manager.append_log(record.task_id, "last useful log")
    manager.set_status(record.task_id, "completed", output=long_output, session_id="child-session")
    loaded = manager.get(record.task_id)
    summary = manager.read_summary(record.task_id)
    rendered = manager.render_tasks()

    assert loaded is not None
    assert loaded.metadata is not None
    assert "output_summary" in loaded.metadata
    assert "[... task output truncated ...]" in summary
    assert "child-session" in summary
    assert "agent=review" in summary
    assert "summarize this task" in summary
    assert "completed=1" in rendered
    assert "worktree=worktrees/task" in rendered
    assert "last_log=last useful log" in rendered


def test_task_manager_resume_resets_incomplete_task(tmp_path: Path) -> None:
    manager = TaskManager(tmp_path)
    record = manager.create("do work", metadata={"agent_type": "review"})
    manager.cancel(record.task_id)

    resumed = manager.resume(record.task_id)

    loaded = manager.get(record.task_id)
    assert resumed
    assert loaded is not None
    assert loaded.status == "queued"
    assert loaded.output == ""
    assert loaded.error == ""
    assert loaded.metadata is not None
    assert loaded.metadata["agent_type"] == "review"
    assert loaded.metadata["resumed_from_status"] == "cancelled"
    assert "Resume requested from cancelled" in manager.read_log(record.task_id)
