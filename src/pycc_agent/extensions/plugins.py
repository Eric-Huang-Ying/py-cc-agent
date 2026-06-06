from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pycc_agent.paths import GlobalPaths, ProjectPaths
from pycc_agent.serde import read_yaml


@dataclass(frozen=True)
class Plugin:
    name: str
    root: Path
    manifest: dict[str, Any] = field(default_factory=dict)

    def command_specs(self) -> dict[str, dict[str, Any]]:
        raw = self.manifest.get("commands", {})
        if isinstance(raw, list):
            return {
                str(item.get("name")): dict(item)
                for item in raw
                if isinstance(item, dict) and item.get("name")
            }
        if isinstance(raw, dict):
            specs: dict[str, dict[str, Any]] = {}
            for name, value in raw.items():
                if isinstance(value, str):
                    specs[str(name)] = {"name": str(name), "command": value}
                elif isinstance(value, dict):
                    specs[str(name)] = {"name": str(name), **value}
            return specs
        return {}

    def hook_specs(self) -> dict[str, list[dict[str, Any]]]:
        raw = self.manifest.get("hooks", {})
        if not isinstance(raw, dict):
            return {}
        hooks: dict[str, list[dict[str, Any]]] = {}
        for event, value in raw.items():
            specs = value if isinstance(value, list) else [value]
            hooks[str(event)] = [
                {"command": item} if isinstance(item, str) else dict(item)
                for item in specs
                if isinstance(item, (str, dict))
            ]
        return hooks

    def mcp_servers(self) -> dict[str, dict[str, Any]]:
        raw = self.manifest.get("mcp", {})
        if isinstance(raw, dict) and isinstance(raw.get("servers"), dict):
            return {str(name): dict(value) for name, value in raw["servers"].items() if isinstance(value, dict)}
        raw = self.manifest.get("mcp_servers", {})
        if isinstance(raw, dict):
            return {str(name): dict(value) for name, value in raw.items() if isinstance(value, dict)}
        return {}

    def skill_paths(self) -> list[Path]:
        paths: list[Path] = []
        raw = self.manifest.get("skills", [])
        if isinstance(raw, dict):
            raw = raw.values()
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, str):
                    candidate = self.root / item
                elif isinstance(item, dict) and item.get("path"):
                    candidate = self.root / str(item["path"])
                else:
                    continue
                if candidate.is_dir():
                    candidate = candidate / "SKILL.md"
                paths.append(candidate)
        default_root = self.root / "skills"
        if default_root.exists():
            paths.extend(sorted(default_root.rglob("SKILL.md")))
        return sorted(set(paths))


class PluginLoader:
    def __init__(self, project_paths: ProjectPaths, global_paths: GlobalPaths):
        self.project_paths = project_paths
        self.global_paths = global_paths

    def load(self) -> list[Plugin]:
        plugins: list[Plugin] = []
        for root in [self.global_paths.plugins, self.project_paths.plugins]:
            if not root.exists():
                continue
            for manifest_path in sorted(root.glob("*/plugin.yaml")):
                manifest = read_yaml(manifest_path, {})
                plugins.append(
                    Plugin(
                        name=str(manifest.get("name") or manifest_path.parent.name),
                        root=manifest_path.parent,
                        manifest=manifest,
                    )
                )
        return plugins
