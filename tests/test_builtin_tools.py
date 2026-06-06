from __future__ import annotations

import json
import subprocess
from pathlib import Path

from pycc_agent.environments import CommandResult, LocalEnvironment
from pycc_agent.tasks import TaskManager
from pycc_agent.tools import ToolContext, builtin
from pycc_agent.tools.builtin import (
    BashTool,
    DiagnosticsTool,
    DiffTool,
    EditTool,
    FileOutlineTool,
    GlobTool,
    GrepTool,
    LSTool,
    MemoryForgetTool,
    MemorySearchTool,
    MemoryWriteTool,
    MultiEditTool,
    PatchTool,
    TaskOutputTool,
    TaskResumeTool,
    TodoWriteTool,
    WriteTool,
)


class FakeRemoteEnvironment:
    name = "ssh"

    def __init__(self, output: str = "", returncode: int = 0):
        self.cwd = "/remote/workspace"
        self.output = output
        self.returncode = returncode
        self.executed: list[str] = []

    def execute(self, command: str, *, cwd: str | None = None, timeout: int | None = None) -> CommandResult:
        self.executed.append(command)
        return CommandResult(output=self.output, returncode=self.returncode)

    def read_file(self, path: str) -> str:
        raise AssertionError("search tools should not read local files through remote env")

    def write_file(self, path: str, content: str) -> None:
        raise AssertionError("search tools should not write through remote env")


def _context(tmp_path: Path) -> ToolContext:
    return ToolContext(
        cwd=tmp_path,
        environment=LocalEnvironment(cwd=str(tmp_path), timeout=10),
        tool_results_dir=tmp_path / ".py-cc-agent" / "tool-results",
    )


def _remote_context(tmp_path: Path, environment: FakeRemoteEnvironment) -> ToolContext:
    return ToolContext(
        cwd=tmp_path,
        environment=environment,
        tool_results_dir=tmp_path / ".py-cc-agent" / "tool-results",
    )


def test_edit_requires_unique_old_text_unless_replace_all(tmp_path: Path) -> None:
    context = _context(tmp_path)
    (tmp_path / "a.txt").write_text("x\nx\n", encoding="utf-8")

    result = EditTool().run({"path": "a.txt", "old": "x", "new": "y"}, context)
    replaced = EditTool().run({"path": "a.txt", "old": "x", "new": "y", "replace_all": True}, context)

    assert not result.ok
    assert "not unique" in result.content
    assert replaced.ok
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "y\ny\n"
    assert "---" in replaced.metadata["diff"]


def test_write_returns_diff_metadata(tmp_path: Path) -> None:
    context = _context(tmp_path)

    result = WriteTool().run({"path": "new.txt", "content": "hello\n"}, context)

    assert result.ok
    assert "+++ " in result.content
    assert result.metadata["path"].endswith("new.txt")
    assert result.metadata["diff"]


def test_ls_lists_files_and_respects_internal_state(tmp_path: Path) -> None:
    context = _context(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('ok')\n", encoding="utf-8")
    (tmp_path / ".py-cc-agent").mkdir()
    (tmp_path / ".py-cc-agent" / "hidden.txt").write_text("hidden", encoding="utf-8")

    result = LSTool().run({"path": ".", "recursive": True}, context)

    assert result.ok
    assert "src" in result.content
    assert "app.py" in result.content
    assert ".py-cc-agent" not in result.content


def test_multi_edit_applies_multiple_replacements(tmp_path: Path) -> None:
    context = _context(tmp_path)
    (tmp_path / "a.txt").write_text("alpha\nbeta\nalpha\n", encoding="utf-8")

    result = MultiEditTool().run(
        {
            "path": "a.txt",
            "edits": [
                {"old": "beta", "new": "BETA"},
                {"old": "alpha", "new": "ALPHA", "replace_all": True},
            ],
        },
        context,
    )

    assert result.ok
    assert result.metadata["replacements"] == 3
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "ALPHA\nBETA\nALPHA\n"


def test_patch_tool_applies_unified_diff(tmp_path: Path) -> None:
    context = _context(tmp_path)
    (tmp_path / "a.txt").write_text("old\n", encoding="utf-8")
    patch = (
        "diff --git a/a.txt b/a.txt\n"
        "index 3367afd..3e75765 100644\n"
        "--- a/a.txt\n"
        "+++ b/a.txt\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )

    result = PatchTool().run({"patch": patch}, context)

    assert result.ok
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "new\n"
    assert result.metadata["files"] == ["a.txt"]
    assert result.metadata["additions"] == 1
    assert result.metadata["removals"] == 1


def test_patch_tool_dry_run_checks_without_modifying(tmp_path: Path) -> None:
    context = _context(tmp_path)
    (tmp_path / "a.txt").write_text("old\n", encoding="utf-8")
    patch = (
        "diff --git a/a.txt b/a.txt\n"
        "index 3367afd..3e75765 100644\n"
        "--- a/a.txt\n"
        "+++ b/a.txt\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )

    result = PatchTool().run({"patch": patch, "dry_run": True}, context)

    assert result.ok
    assert "dry-run" in result.content
    assert "files=a.txt" in result.content
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "old\n"
    assert result.metadata["dry_run"] is True


def test_diff_tool_reports_git_diff(tmp_path: Path) -> None:
    context = _context(tmp_path)
    (tmp_path / "a.txt").write_text("old\n", encoding="utf-8")
    import subprocess

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "add", "a.txt"], cwd=tmp_path, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(
        ["git", "-c", "user.name=PyCC Test", "-c", "user.email=pycc@example.test", "commit", "-m", "init"],
        cwd=tmp_path,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    (tmp_path / "a.txt").write_text("new\n", encoding="utf-8")

    result = DiffTool().run({"mode": "full", "path": "a.txt"}, context)

    assert result.ok
    assert "-old" in result.content
    assert "+new" in result.content
    assert "Structured diff summary:" in result.content
    assert result.metadata["additions"] == 1
    assert result.metadata["deletions"] == 1
    assert result.metadata["files"] == [{"path": "a.txt", "additions": 1, "deletions": 1}]


def test_diff_tool_reports_untracked_files(tmp_path: Path) -> None:
    context = _context(tmp_path)
    import subprocess

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, stdout=subprocess.DEVNULL)
    (tmp_path / "untracked.txt").write_text("new\n", encoding="utf-8")

    result = DiffTool().run({"mode": "summary"}, context)

    assert result.ok
    assert result.metadata["untracked"] == ["untracked.txt"]
    assert "untracked=1" in result.content
    assert "untracked.txt" in result.content


def test_diagnostics_tool_reports_python_syntax_error(tmp_path: Path) -> None:
    context = _context(tmp_path)
    (tmp_path / "bad.py").write_text("def broken(:\n    pass\n", encoding="utf-8")

    result = DiagnosticsTool().run({"path": "bad.py", "include_ruff": False, "include_pyright": False}, context)

    assert not result.ok
    assert "issues=" in result.content
    assert result.metadata["diagnostics"]


def test_diagnostics_tool_reports_typescript_and_eslint_issues(tmp_path: Path, monkeypatch) -> None:
    context = _context(tmp_path)
    (tmp_path / "package.json").write_text("{}", encoding="utf-8")
    (tmp_path / "app.ts").write_text("const value: number = 'bad';\n", encoding="utf-8")
    monkeypatch.setattr(builtin, "_find_executable", lambda _cwd, name: name)

    def fake_run(args, **_kwargs):
        if args[0] == "tsc":
            return subprocess.CompletedProcess(
                args,
                1,
                stdout="app.ts(1,7): error TS2322: Type 'string' is not assignable to type 'number'.\n",
            )
        if args[0] == "eslint":
            return subprocess.CompletedProcess(
                args,
                1,
                stdout=json.dumps(
                    [
                        {
                            "filePath": str(tmp_path / "app.ts"),
                            "messages": [
                                {
                                    "line": 1,
                                    "column": 7,
                                    "severity": 2,
                                    "ruleId": "@typescript-eslint/no-unused-vars",
                                    "message": "'value' is assigned a value but never used.",
                                }
                            ],
                        }
                    ]
                ),
            )
        raise AssertionError(f"unexpected command: {args}")

    monkeypatch.setattr(builtin.subprocess, "run", fake_run)

    result = DiagnosticsTool().run({"path": "app.ts"}, context)

    assert not result.ok
    assert "tsc" in result.content
    assert "eslint" in result.content
    sources = {item["source"] for item in result.metadata["diagnostics"]}
    assert sources == {"tsc", "eslint"}
    assert any(item["message"].startswith("TS2322") for item in result.metadata["diagnostics"])
    assert any("no-unused-vars" in item["message"] for item in result.metadata["diagnostics"])


def test_file_outline_reports_python_symbols(tmp_path: Path) -> None:
    context = _context(tmp_path)
    (tmp_path / "mod.py").write_text(
        "import os\n\n"
        "class Service:\n"
        "    def run(self, value):\n"
        "        return value\n\n"
        "async def main():\n"
        "    return Service()\n",
        encoding="utf-8",
    )

    result = FileOutlineTool().run({"path": "mod.py"}, context)

    assert result.ok
    assert "import os" in result.content
    assert "class Service" in result.content
    assert "def run(self, value)" in result.content
    assert "async def main()" in result.content


def test_file_outline_reports_javascript_and_typescript_symbols(tmp_path: Path) -> None:
    context = _context(tmp_path)
    (tmp_path / "app.tsx").write_text(
        "import React from 'react';\n"
        "export interface Props { name: string }\n"
        "export type Mode = 'read' | 'write';\n"
        "export class Widget extends React.Component<Props> {\n"
        "  render() {\n"
        "    return null;\n"
        "  }\n"
        "}\n"
        "export async function loadData(id: string) {\n"
        "  return id;\n"
        "}\n"
        "export const useWidget = (name: string) => name;\n",
        encoding="utf-8",
    )

    result = FileOutlineTool().run({"path": "app.tsx"}, context)

    assert result.ok
    assert result.metadata["language"] == "typescript"
    assert "import React" in result.content
    assert "interface Props" in result.content
    assert "type Mode" in result.content
    assert "class Widget extends React.Component<Props>" in result.content
    assert "method render()" in result.content
    assert "async function loadData(id: string)" in result.content
    assert "const useWidget = (name: string) =>" in result.content


def test_file_outline_reports_markdown_headings_and_skips_fenced_code(tmp_path: Path) -> None:
    context = _context(tmp_path)
    (tmp_path / "README.md").write_text(
        "# Project\n\n"
        "```md\n"
        "# Not A Real Heading\n"
        "```\n\n"
        "## Usage\n"
        "### Diagnostics\n",
        encoding="utf-8",
    )

    result = FileOutlineTool().run({"path": "README.md"}, context)

    assert result.ok
    assert result.metadata["language"] == "markdown"
    assert "h1 Project" in result.content
    assert "h2 Usage" in result.content
    assert "h3 Diagnostics" in result.content
    assert "Not A Real Heading" not in result.content


def test_glob_respects_gitignore_and_internal_state(tmp_path: Path) -> None:
    context = _context(tmp_path)
    (tmp_path / ".gitignore").write_text("ignored/\n", encoding="utf-8")
    (tmp_path / "kept").mkdir()
    (tmp_path / "kept" / "a.py").write_text("", encoding="utf-8")
    (tmp_path / "ignored").mkdir()
    (tmp_path / "ignored" / "b.py").write_text("", encoding="utf-8")
    (tmp_path / ".py-cc-agent").mkdir()
    (tmp_path / ".py-cc-agent" / "c.py").write_text("", encoding="utf-8")

    result = GlobTool().run({"pattern": "**/*.py"}, context)

    assert "kept" in result.content
    assert "ignored" not in result.content
    assert ".py-cc-agent" not in result.content


def test_bash_records_execution_metadata(tmp_path: Path) -> None:
    context = _context(tmp_path)

    result = BashTool().run({"command": "python --version"}, context)

    assert result.ok
    assert result.metadata["command"] == "python --version"
    assert result.metadata["cwd"] == str(tmp_path)
    assert isinstance(result.metadata["duration_ms"], int)
    assert result.metadata["risk"] == "readonly"


def test_grep_python_fallback_reports_engine(tmp_path: Path, monkeypatch) -> None:
    context = _context(tmp_path)
    (tmp_path / "a.txt").write_text("needle\n", encoding="utf-8")
    monkeypatch.setattr(builtin.shutil, "which", lambda _name: None)

    result = GrepTool().run({"pattern": "needle"}, context)

    assert "needle" in result.content
    assert result.metadata["engine"] == "python"


def test_remote_grep_uses_environment_execute_and_remote_path(tmp_path: Path) -> None:
    environment = FakeRemoteEnvironment("__PYCC_GREP_ENGINE__:remote-rg\nsrc/app.py:1: needle\n")
    context = _remote_context(tmp_path, environment)

    result = GrepTool().run({"pattern": "needle", "path": "src"}, context)

    assert result.ok
    assert "src/app.py:1: needle" in result.content
    assert result.metadata["engine"] == "remote-rg"
    assert result.metadata["path"] == "/remote/workspace/src"
    assert len(environment.executed) == 1
    command = environment.executed[0]
    assert "/remote/workspace/src" in command
    assert ".py-cc-agent" in command
    assert ".git" in command


def test_remote_glob_uses_environment_execute_and_filters_internal_state(tmp_path: Path) -> None:
    environment = FakeRemoteEnvironment("src/app.py\n")
    context = _remote_context(tmp_path, environment)

    result = GlobTool().run({"pattern": "**/*.py"}, context)

    assert result.ok
    assert result.content == "src/app.py"
    assert result.metadata["engine"] == "remote-python-glob"
    assert result.metadata["pattern"] == "/remote/workspace/**/*.py"
    assert len(environment.executed) == 1
    command = environment.executed[0]
    assert "/remote/workspace/**/*.py" in command
    assert ".py-cc-agent" in command
    assert ".git" in command


def test_task_resume_tool_delegates_to_runtime_handler(tmp_path: Path) -> None:
    context = _context(tmp_path)
    calls: list[tuple[str, bool]] = []

    def resume_task(task_id: str, *, background: bool = True) -> str:
        calls.append((task_id, background))
        return f"{task_id} resumed foreground={not background}"

    context.resume_task = resume_task

    result = TaskResumeTool().run({"task_id": "task_123", "background": False}, context)

    assert result.ok
    assert result.content == "task_123 resumed foreground=True"
    assert calls == [("task_123", False)]


def test_task_output_tool_can_return_summary(tmp_path: Path) -> None:
    context = _context(tmp_path)

    manager = TaskManager(tmp_path / "tasks")
    task = manager.create("produce output")
    manager.set_status(task.task_id, "completed", output="hello\n" + "x" * 1300)
    context.task_manager = manager

    result = TaskOutputTool().run({"task_id": task.task_id, "summary": True}, context)

    assert result.ok
    assert task.task_id in result.content
    assert "[... task output truncated ...]" in result.content


def test_task_resume_tool_fails_without_runtime_handler(tmp_path: Path) -> None:
    result = TaskResumeTool().run({"task_id": "task_123"}, _context(tmp_path))

    assert not result.ok
    assert "No task resume handler configured" in result.content


def test_todo_write_normalizes_persists_and_summarizes(tmp_path: Path) -> None:
    context = _context(tmp_path)
    context.session_id = "session_123"

    result = TodoWriteTool().run(
        {
            "todos": [
                {"content": "Inspect runtime", "status": "completed", "priority": "high"},
                {"content": "Wire todo state", "status": "in_progress"},
                {"content": "Document workflow"},
            ]
        },
        context,
    )

    path = tmp_path / ".py-cc-agent" / "tasks" / "todo.yaml"
    text = path.read_text(encoding="utf-8")
    assert result.ok
    assert "total=3" in result.content
    assert result.metadata["in_progress"] == 1
    assert result.metadata["current"] == "Wire todo state"
    assert "source_session_id: session_123" in text
    assert "priority: medium" in text
    assert "todo_" in text


def test_todo_write_rejects_multiple_in_progress_items(tmp_path: Path) -> None:
    context = _context(tmp_path)

    try:
        TodoWriteTool().run(
            {
                "todos": [
                    {"content": "A", "status": "in_progress"},
                    {"content": "B", "status": "in_progress"},
                ]
            },
            context,
        )
    except ValueError as exc:
        assert "only one todo can be in_progress" in str(exc)
    else:
        raise AssertionError("expected TodoWriteTool to reject multiple in-progress todos")


def test_memory_tools_write_search_and_forget(tmp_path: Path) -> None:
    context = _context(tmp_path)

    written = MemoryWriteTool().run(
        {
            "name": "pytest workflow",
            "body": "Use pytest -q for focused diagnostics.",
            "memory_type": "project",
        },
        context,
    )
    searched = MemorySearchTool().run({"query": "pytest diagnostics"}, context)
    forgotten = MemoryForgetTool().run({"query": "focused diagnostics"}, context)
    searched_again = MemorySearchTool().run({"query": "pytest diagnostics"}, context)

    assert written.ok
    assert "pytest-workflow" in written.metadata["path"]
    assert searched.ok
    assert "pytest workflow" in searched.content or "pytest-workflow" in searched.content
    assert forgotten.ok
    assert "Forgot memories" in forgotten.content
    assert searched_again.content == "No matching memories."
