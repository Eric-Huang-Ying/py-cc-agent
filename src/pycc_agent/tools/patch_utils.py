from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class PatchSummary:
    files: tuple[str, ...]
    additions: int
    removals: int
    hunks: tuple[str, ...]


def summarize_patch(patch: str) -> PatchSummary:
    files: list[str] = []
    hunks: list[str] = []
    additions = 0
    removals = 0
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            files.extend(_diff_git_paths(line))
        elif line.startswith(("+++ ", "--- ")):
            value = _normalize_patch_path(line[4:].strip())
            if value and value not in files:
                files.append(value)
        elif line.startswith("@@"):
            hunks.append(line)
        elif line.startswith("+"):
            additions += 1
        elif line.startswith("-"):
            removals += 1
    return PatchSummary(
        files=tuple(dict.fromkeys(files)),
        additions=additions,
        removals=removals,
        hunks=tuple(hunks),
    )


def _diff_git_paths(line: str) -> list[str]:
    match = re.match(r"diff --git\s+(.+?)\s+(.+)$", line)
    if not match:
        return []
    return [path for path in (_normalize_patch_path(match.group(1)), _normalize_patch_path(match.group(2))) if path]


def _normalize_patch_path(value: str) -> str:
    value = value.strip().strip("\"'")
    if value == "/dev/null":
        return ""
    if value.startswith(("a/", "b/")):
        value = value[2:]
    return value
