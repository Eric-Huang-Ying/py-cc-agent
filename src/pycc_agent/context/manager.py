from __future__ import annotations

import subprocess
from collections import Counter
from typing import Any

from pycc_agent.context.budget import ContextBudget
from pycc_agent.context.instructions import InstructionLoader
from pycc_agent.context.memory import MemoryStore
from pycc_agent.extensions.skills import SkillLoader
from pycc_agent.paths import GlobalPaths, ProjectPaths


class ContextManager:
    def __init__(self, project_paths: ProjectPaths, global_paths: GlobalPaths):
        self.project_paths = project_paths
        self.global_paths = global_paths

    def build_system_prompt(self, tool_names: list[str], *, user_prompt: str = "") -> str:
        budget = ContextBudget()
        budget.add(
            "You are py-cc-agent, a local coding agent inspired by cc.\n"
            "Use tools to inspect, edit, test, and explain code. Prefer small verified steps.\n"
            "For coding tasks: read before writing, use Edit/MultiEdit/Patch carefully, "
            "then inspect Diff and run Diagnostics or focused tests before the final summary. "
            "Final summaries should include changed files, verification commands, and remaining risks.",
            priority=0,
        )
        budget.add(f"Workspace: {self.project_paths.root}\nGit: {self._git_summary()}", priority=5)
        budget.add(InstructionLoader(self.project_paths, self.global_paths).render_context(), priority=10)
        budget.add(MemoryStore(self.project_paths.memory).render_context(user_prompt=user_prompt), priority=20)
        budget.add(SkillLoader(self.project_paths, self.global_paths).render_context(user_prompt=user_prompt), priority=30)
        budget.add(self._project_index(), priority=50)
        budget.add(f"Available tools: {', '.join(tool_names)}", priority=80)
        return budget.render()

    def build_compact_recovery_context(self, transcript: list[Any]) -> str:
        budget = ContextBudget(max_chars=18_000, max_tokens=4500)
        budget.add(
            "Compact recovery context:\n"
            "Use this together with the compact transcript summary when resuming. "
            "Re-check files before editing because the workspace may have changed after compaction.",
            priority=0,
        )
        budget.add(InstructionLoader(self.project_paths, self.global_paths).render_context(max_files=8, max_chars_per_file=2000), priority=10)
        memory_store = MemoryStore(self.project_paths.memory)
        recovery_query = self._recovery_query(transcript)
        memory_context = memory_store.render_context(max_files=8, max_chars_per_file=2000, user_prompt=recovery_query)
        if not memory_context:
            memory_context = memory_store.render_context(max_files=8, max_chars_per_file=2000)
        budget.add(memory_context, priority=20)
        budget.add(SkillLoader(self.project_paths, self.global_paths).render_context(), priority=30)
        recent_files = self._recent_tool_paths(transcript)
        if recent_files:
            budget.add("Recent files referenced by tool calls:\n" + "\n".join(f"- {path}" for path in recent_files), priority=40)
        artifacts = self._tool_artifacts(transcript)
        if artifacts:
            budget.add("Tool result artifacts preserved on disk:\n" + "\n".join(f"- {path}" for path in artifacts), priority=45)
        return budget.render()

    def _git_summary(self) -> str:
        try:
            branch = subprocess.check_output(
                ["git", "branch", "--show-current"],
                cwd=self.project_paths.root,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            return branch or "detached/unknown"
        except Exception:
            return "not a git repository"

    def _project_index(self) -> str:
        ignored = {".git", ".py-cc-agent", "__pycache__", "node_modules", ".venv", "venv", "dist", "build"}
        files = []
        for path in self.project_paths.root.rglob("*"):
            if any(part in ignored for part in path.parts):
                continue
            if path.is_file():
                files.append(path)
            if len(files) >= 500:
                break
        if not files:
            return "Project index: no files found."
        extensions = Counter(path.suffix.lower() or "<none>" for path in files)
        important_names = {
            "pyproject.toml",
            "package.json",
            "README.md",
            "setup.py",
            "requirements.txt",
            "Cargo.toml",
            "go.mod",
            "Makefile",
        }
        important = [
            str(path.relative_to(self.project_paths.root))
            for path in files
            if path.name in important_names
        ][:12]
        top_dirs = sorted({path.relative_to(self.project_paths.root).parts[0] for path in files})[:12]
        lines = [
            "Project index:",
            f"- scanned_files: {len(files)}",
            "- top_extensions: "
            + ", ".join(f"{suffix}={count}" for suffix, count in extensions.most_common(8)),
            "- top_dirs: " + (", ".join(top_dirs) if top_dirs else "<root only>"),
        ]
        if important:
            lines.append("- important_files: " + ", ".join(important))
        status = self._git_status()
        if status:
            lines.append("- git_status:\n" + status)
        return "\n".join(lines)

    def _git_status(self) -> str:
        try:
            status = subprocess.check_output(
                ["git", "status", "--short"],
                cwd=self.project_paths.root,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            return "\n".join(f"  {line}" for line in status.splitlines()[:20])
        except Exception:
            return ""

    def _recent_tool_paths(self, transcript: list[Any], *, limit: int = 24) -> list[str]:
        paths: list[str] = []
        for event in reversed(transcript):
            for call in reversed(list(getattr(event, "extra", {}).get("tool_calls") or [])):
                data = call if isinstance(call, dict) else {}
                self._collect_path_values(data.get("input") or {}, paths)
                if len(paths) >= limit:
                    return paths[:limit]
        return paths[:limit]

    def _tool_artifacts(self, transcript: list[Any], *, limit: int = 12) -> list[str]:
        artifacts: list[str] = []
        seen: set[str] = set()
        for event in reversed(transcript):
            extra = getattr(event, "extra", {})
            artifact = extra.get("artifact_path")
            if artifact and artifact not in seen:
                artifacts.append(str(artifact))
                seen.add(str(artifact))
            if len(artifacts) >= limit:
                break
        return artifacts

    def _recovery_query(self, transcript: list[Any], *, limit: int = 4000) -> str:
        parts: list[str] = []
        for event in reversed(transcript[-40:]):
            if getattr(event, "role", "") == "system":
                continue
            content = str(getattr(event, "content", "") or "")
            if content:
                parts.append(content)
            extra = getattr(event, "extra", {}) or {}
            if extra:
                self._collect_path_values(extra, parts)
            if sum(len(part) for part in parts) >= limit:
                break
        return "\n".join(parts)[:limit]

    def _collect_path_values(self, value: Any, output: list[str]) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"path", "file_path", "target", "source", "destination"}:
                    self._append_unique_path(str(item), output)
                elif key in {"paths", "files"} or isinstance(item, dict | list):
                    self._collect_path_values(item, output)
            return
        if isinstance(value, list):
            for item in value:
                self._collect_path_values(item, output)

    @staticmethod
    def _append_unique_path(path: str, output: list[str]) -> None:
        normalized = path.strip()
        if not normalized or normalized in output:
            return
        output.append(normalized)


def compact_messages_text(messages: list[str], *, max_chars: int = 20_000) -> str:
    joined = "\n\n".join(messages)
    if len(joined) <= max_chars:
        return joined
    head = joined[: max_chars // 2]
    tail = joined[-max_chars // 2 :]
    return f"{head}\n\n[... compacted ...]\n\n{tail}"
