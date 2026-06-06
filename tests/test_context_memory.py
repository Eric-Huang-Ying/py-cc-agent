from __future__ import annotations

from pathlib import Path

from pycc_agent.config import ConfigManager
from pycc_agent.context import ContextBudget, ContextManager, MemoryStore
from pycc_agent.events import ModelResponse
from pycc_agent.extensions import SkillLoader
from pycc_agent.models import ModelProviderError, ScriptedModelProvider
from pycc_agent.runtime import AgentRuntime


def test_memory_store_crud_and_context_render(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory")

    entry = store.write("Project Notes", "Remember the build command.")
    feedback = store.write("Build Feedback", "Prefer focused tests.", memory_type="feedback")
    read = store.read("Project Notes")

    assert entry.name == "Project-Notes"
    assert feedback.path.parent.name == "feedback"
    assert "feedback/Build-Feedback" in [item.name for item in store.list()]
    assert read is not None
    assert "build command" in read.body
    assert "Project memory" in store.render_context()
    assert store.delete("Project Notes")
    assert store.delete("Build Feedback")
    assert store.list() == []


def test_memory_store_frontmatter_search_forget_and_doctor(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory")
    store.write("Testing Notes", "Use pytest -q for focused Python tests.", memory_type="project")
    store.write("User Style", "User prefers concise Chinese summaries.", memory_type="user")

    matches = store.search("pytest python", limit=2)
    rendered = store.render_context(user_prompt="fix pytest failure")
    doctor = store.doctor()
    removed = store.forget("Chinese summaries")

    assert matches[0].name == "project/Testing-Notes"
    assert matches[0].score > 0
    assert matches[0].tags
    assert "score=" in rendered
    assert "entries=2" in doctor
    assert removed[0].name == "user/User-Style"
    assert store.read("User Style") is None


def test_memory_search_uses_exact_terms_not_substring_false_matches(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory")
    store.write("Release Notes", "Use the latest deployment image.", memory_type="reference")
    store.write("Testing Workflow", "Use pytest -q for test failures.", memory_type="project")

    matches = store.search("test", limit=5)

    assert [match.name for match in matches] == ["project/Testing-Workflow"]


def test_memory_search_prioritizes_path_metadata(tmp_path: Path) -> None:
    root = tmp_path / "memory"
    path_memory = root / "project" / "app-path.md"
    body_memory = root / "project" / "body-only.md"
    path_memory.parent.mkdir(parents=True)
    path_memory.write_text(
        "---\n"
        "title: App Path\n"
        "type: project\n"
        "paths: [src/app.py]\n"
        "updated_at: '2026-01-01T00:00:00Z'\n"
        "---\n"
        "General implementation notes.\n",
        encoding="utf-8",
    )
    body_memory.write_text(
        "---\n"
        "title: Body Only\n"
        "type: project\n"
        "updated_at: '2026-01-01T00:00:00Z'\n"
        "---\n"
        "Mentions src/app.py once in prose.\n",
        encoding="utf-8",
    )
    store = MemoryStore(root)

    matches = store.search("src/app.py", limit=2)

    assert matches[0].name == "project/app-path"
    assert matches[0].score > matches[1].score


def test_context_budget_uses_token_estimate() -> None:
    budget = ContextBudget(max_chars=10_000, max_tokens=10)

    budget.add("x" * 200)
    rendered = budget.render()

    assert len(rendered) < 200
    assert "context budget truncated" in rendered


def test_context_budget_renders_higher_priority_sections_first() -> None:
    budget = ContextBudget(max_chars=80, max_tokens=None)

    budget.add("low priority " * 20, priority=100)
    budget.add("HIGH PRIORITY CONTEXT", priority=0)
    rendered = budget.render()

    assert rendered.index("HIGH PRIORITY CONTEXT") < rendered.index("low priority")
    assert rendered.startswith("<!-- priority=0 -->")


def test_context_manager_includes_pycc_instructions_and_includes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    (tmp_path / "included.md").write_text("Run tests with pytest -q.", encoding="utf-8")
    (tmp_path / "PYCC.md").write_text(
        "Project rule: keep changes focused.\n@included.md\n",
        encoding="utf-8",
    )

    prompt = ContextManager(config.project_paths, config.global_paths).build_system_prompt(["Read"])

    assert "Codebase and user instructions:" in prompt
    assert "Project rule: keep changes focused." in prompt
    assert "Run tests with pytest -q." in prompt


def test_skill_loader_parses_frontmatter_and_triggers(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    skill_dir = config.project_paths.skills / "pytest"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "description: Python testing workflow\n"
        "triggers: [pytest, failing test]\n"
        "---\n"
        "Run focused tests first.",
        encoding="utf-8",
    )

    loader = SkillLoader(config.project_paths, config.global_paths)
    skill = loader.load()[0]
    rendered = loader.render_context(user_prompt="fix a pytest failure")

    assert skill.description == "Python testing workflow"
    assert skill.triggers == ("pytest", "failing test")
    assert "Triggered skill instructions" in rendered
    assert "Run focused tests first" in rendered


def test_context_manager_includes_project_index_memory_and_triggered_skill(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    MemoryStore(config.project_paths.memory).write("notes", "Use ruff.")
    skill_dir = config.project_paths.skills / "ruff"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\ntriggers: [ruff]\n---\nRun ruff check.",
        encoding="utf-8",
    )

    prompt = ContextManager(config.project_paths, config.global_paths).build_system_prompt(
        ["Read"],
        user_prompt="please run ruff",
    )

    assert "Project index:" in prompt
    assert "pyproject.toml" in prompt
    assert "Project memory:" in prompt
    assert "Run ruff check." in prompt


def test_compact_rewrites_transcript_for_resume(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    runtime = AgentRuntime(
        cwd=tmp_path,
        config=config,
        model=ScriptedModelProvider([ModelResponse(content="done")]),
    )
    runtime.run("hello")

    boundary = runtime.compact()
    loaded = runtime.session_store.load()

    assert boundary.type == "compact_boundary"
    assert boundary.extra["remaining_events"] == len(loaded)
    assert boundary.extra["original_events"] >= 1
    assert len(loaded) == 3
    assert loaded[-2].type == "compact_boundary"
    assert loaded[-1].type == "compact_recovery"
    assert "Compact recovery context" in loaded[-1].content


def test_compact_prefers_provider_summary(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    runtime = AgentRuntime(
        cwd=tmp_path,
        config=config,
        model=ScriptedModelProvider(
            [
                ModelResponse(content="first answer"),
                ModelResponse(content="summary from provider"),
            ]
        ),
    )
    runtime.run("hello")

    boundary = runtime.compact()

    assert boundary.content == "summary from provider"
    assert boundary.extra["summary_strategy"] == "provider"


def test_compact_falls_back_after_provider_failure(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)

    class FailingCompactProvider(ScriptedModelProvider):
        def query(self, messages, tools):
            if messages and messages[0].role == "system" and "compactor" in str(messages[0].content):
                raise ModelProviderError("compact unavailable", category="transient", retryable=True)
            return super().query(messages, tools)

    runtime = AgentRuntime(
        cwd=tmp_path,
        config=config,
        model=FailingCompactProvider([ModelResponse(content="first answer")]),
    )
    runtime.run("important user goal")

    boundary = runtime.compact()

    assert "important user goal" in boundary.content
    assert boundary.extra["summary_strategy"] == "extractive"
    assert boundary.extra["compact_failures"] == 1


def test_compact_recovery_preserves_memory_recent_files_and_artifacts(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    MemoryStore(config.project_paths.memory).write("notes", "Remember to run pytest.")
    runtime = AgentRuntime(
        cwd=tmp_path,
        config=config,
        model=ScriptedModelProvider([ModelResponse(content="done")]),
    )
    runtime.run("hello")
    runtime.messages[-1].extra["tool_calls"] = [
        {
            "id": "call_1",
            "name": "Read",
            "input": {"path": "README.md"},
        }
    ]
    runtime.messages.append(
        runtime.messages[-1].model_copy(
            update={
                "role": "tool",
                "type": "tool_result",
                "content": "large output",
                "extra": {
                    "tool_call_id": "call_1",
                    "tool_name": "Read",
                    "artifact_path": str(config.project_paths.tool_results / "Read-large.txt"),
                },
            }
        )
    )

    runtime.compact()
    recovery = runtime.messages[-1]

    assert recovery.type == "compact_recovery"
    assert "Remember to run pytest." in recovery.content
    assert "README.md" in recovery.content
    assert "Read-large.txt" in recovery.content


def test_compact_recovery_uses_relevant_memory_search(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    config = ConfigManager.create(tmp_path)
    MemoryStore(config.project_paths.memory).write(
        "pytest diagnostics",
        "Use python -m pytest -q when diagnostics mention tests.",
    )
    MemoryStore(config.project_paths.memory).write(
        "docker deployment",
        "Deployment uses docker compose on the staging host.",
    )
    runtime = AgentRuntime(
        cwd=tmp_path,
        config=config,
        model=ScriptedModelProvider([ModelResponse(content="done")]),
    )
    runtime.run("fix pytest diagnostics")

    runtime.compact()
    recovery = runtime.messages[-1]

    assert "pytest-diagnostics" in recovery.content
    assert "python -m pytest -q" in recovery.content
    assert "docker compose" not in recovery.content
