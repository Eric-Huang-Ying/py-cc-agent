from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pycc_agent.paths import GlobalPaths, ProjectPaths

TEXT_EXTENSIONS = {
    ".md",
    ".txt",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".sh",
    ".ps1",
    ".bat",
    ".cmd",
}


@dataclass(frozen=True)
class InstructionFile:
    path: Path
    content: str
    source: str
    truncated: bool = False


class InstructionLoader:
    def __init__(self, project_paths: ProjectPaths, global_paths: GlobalPaths):
        self.project_paths = project_paths
        self.global_paths = global_paths

    def load(self) -> list[InstructionFile]:
        files: list[tuple[Path, str]] = []
        files.extend(self._candidate(self.global_paths.root / "PYCC.md", "global"))
        for directory in reversed([self.project_paths.root, *self.project_paths.root.parents]):
            files.extend(self._candidate(directory / "PYCC.md", "project"))
            files.extend(self._candidate(directory / "CLAUDE.md", "project"))
            files.extend(self._candidate(directory / ".py-cc-agent" / "PYCC.md", "project"))
            files.extend(self._candidate(directory / ".claude" / "CLAUDE.md", "project"))
            files.extend((path, "rules") for path in sorted((directory / ".py-cc-agent" / "rules").glob("*.md")))
            files.extend((path, "rules") for path in sorted((directory / ".claude" / "rules").glob("*.md")))
            files.extend(self._candidate(directory / "PYCC.local.md", "local"))

        loaded: list[InstructionFile] = []
        seen: set[Path] = set()
        for path, source in files:
            loaded.extend(self._read_with_includes(path, source=source, seen=seen))
        return loaded

    def render_context(self, *, max_files: int = 20, max_chars_per_file: int = 20_000) -> str:
        entries = self.load()
        if not entries:
            return ""
        lines = ["Codebase and user instructions:"]
        for entry in entries[:max_files]:
            content = entry.content[:max_chars_per_file]
            suffix = "\n\n> WARNING: instruction file was truncated." if entry.truncated or len(entry.content) > max_chars_per_file else ""
            lines.append(f"## {entry.source}: {entry.path}\n{content}{suffix}")
        return "\n\n".join(lines)

    @staticmethod
    def _candidate(path: Path, source: str) -> list[tuple[Path, str]]:
        return [(path, source)] if path.exists() and path.is_file() else []

    def _read_with_includes(self, path: Path, *, source: str, seen: set[Path]) -> list[InstructionFile]:
        resolved = path.resolve()
        if resolved in seen or not self._is_text_file(resolved):
            return []
        seen.add(resolved)
        raw = resolved.read_text(encoding="utf-8", errors="replace")
        output: list[InstructionFile] = []
        for include in self._includes(raw, resolved.parent):
            output.extend(self._read_with_includes(include, source=f"include:{source}", seen=seen))
        truncated = len(raw) > 40_000
        output.append(InstructionFile(resolved, raw[:40_000], source, truncated=truncated))
        return output

    @staticmethod
    def _includes(text: str, base: Path) -> list[Path]:
        includes = []
        in_code = False
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            match = re.match(r"^@([^\s`]+)$", stripped)
            if not match:
                continue
            raw = match.group(1)
            if raw.startswith("~/"):
                path = Path.home() / raw[2:]
            else:
                path = Path(raw)
                if not path.is_absolute():
                    path = base / path
            if path.exists() and path.is_file():
                includes.append(path)
        return includes

    @staticmethod
    def _is_text_file(path: Path) -> bool:
        return path.suffix.lower() in TEXT_EXTENSIONS or path.name in {"Makefile", "Dockerfile"}
