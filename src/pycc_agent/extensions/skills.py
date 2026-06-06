from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from pycc_agent.extensions.plugins import PluginLoader
from pycc_agent.paths import GlobalPaths, ProjectPaths


@dataclass(frozen=True)
class Skill:
    name: str
    path: Path
    body: str
    description: str = ""
    triggers: tuple[str, ...] = ()

    def matches(self, text: str) -> bool:
        lowered = text.lower()
        return any(trigger.lower() in lowered for trigger in self.triggers)


class SkillLoader:
    def __init__(self, project_paths: ProjectPaths, global_paths: GlobalPaths):
        self.project_paths = project_paths
        self.global_paths = global_paths

    def load(self) -> list[Skill]:
        skills: list[Skill] = []
        for root in [self.global_paths.skills, self.project_paths.skills]:
            if not root.exists():
                continue
            for path in sorted(root.rglob("SKILL.md")):
                skills.append(self._load_skill(path.parent.name, path))
        for plugin in PluginLoader(self.project_paths, self.global_paths).load():
            for path in plugin.skill_paths():
                if path.exists():
                    skills.append(self._load_skill(f"{plugin.name}:{path.parent.name}", path))
        return skills

    def render_context(self, *, user_prompt: str = "") -> str:
        skills = self.load()
        if not skills:
            return ""
        triggered = [skill for skill in skills if user_prompt and skill.matches(user_prompt)]
        rendered = ["Available skills:"]
        for skill in skills:
            suffix = f" - {skill.description}" if skill.description else ""
            triggers = f" triggers={list(skill.triggers)}" if skill.triggers else ""
            rendered.append(f"- {skill.name}{suffix}{triggers}")
        if triggered:
            rendered.append("Triggered skill instructions:")
            for skill in triggered:
                rendered.append(f"## {skill.name}\n{skill.body[:4000]}")
        return "\n\n".join(rendered)

    @staticmethod
    def _load_skill(name: str, path: Path) -> Skill:
        raw = path.read_text(encoding="utf-8", errors="replace")
        metadata: dict = {}
        body = raw
        if raw.startswith("---\n"):
            _start, _sep, rest = raw.partition("---\n")
            frontmatter, sep, remainder = rest.partition("---\n")
            if sep:
                metadata = yaml.safe_load(frontmatter) or {}
                body = remainder.lstrip()
        triggers = metadata.get("triggers") or metadata.get("trigger") or []
        if isinstance(triggers, str):
            triggers = [triggers]
        return Skill(
            name=name,
            path=path,
            body=body,
            description=str(metadata.get("description") or ""),
            triggers=tuple(str(trigger) for trigger in triggers),
        )
