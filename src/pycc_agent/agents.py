from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class AgentDefinition:
    name: str
    path: Path
    prompt: str
    description: str = ""
    tools: tuple[str, ...] = ()
    model: str = ""
    max_turns: int | None = None
    cost_limit: float | None = None


class AgentDefinitionLoader:
    def __init__(self, root: Path):
        self.root = root

    def load(self) -> list[AgentDefinition]:
        if not self.root.exists():
            return []
        return [self._load(path) for path in sorted(self.root.rglob("*.md"))]

    def find(self, name: str) -> AgentDefinition | None:
        needle = name.lower()
        for definition in self.load():
            if definition.name.lower() == needle or definition.path.stem.lower() == needle:
                return definition
        return None

    @staticmethod
    def _load(path: Path) -> AgentDefinition:
        raw = path.read_text(encoding="utf-8", errors="replace")
        metadata: dict[str, Any] = {}
        body = raw
        if raw.startswith("---\n"):
            _start, _sep, rest = raw.partition("---\n")
            frontmatter, sep, remainder = rest.partition("---\n")
            if sep:
                loaded = yaml.safe_load(frontmatter) or {}
                metadata = loaded if isinstance(loaded, dict) else {}
                body = remainder.lstrip()
        tools = metadata.get("tools") or []
        if isinstance(tools, str):
            tools = [item.strip() for item in tools.split(",") if item.strip()]
        budget = metadata.get("budget") if isinstance(metadata.get("budget"), dict) else {}
        max_turns = metadata.get("max_turns") or budget.get("max_turns")
        cost_limit = metadata.get("cost_limit") or budget.get("cost_limit")
        return AgentDefinition(
            name=str(metadata.get("name") or path.stem),
            path=path,
            prompt=body.strip(),
            description=str(metadata.get("description") or ""),
            tools=tuple(str(tool) for tool in tools),
            model=str(metadata.get("model") or ""),
            max_turns=int(max_turns) if max_turns is not None else None,
            cost_limit=float(cost_limit) if cost_limit is not None else None,
        )
