from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pycc_agent.extensions import PluginLoader
from pycc_agent.paths import GlobalPaths, ProjectPaths

HookFn = Callable[[dict[str, Any]], dict[str, Any] | None]


@dataclass(frozen=True)
class ScriptHook:
    plugin_name: str
    plugin_root: Path
    spec: dict[str, Any]

    def __call__(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        command = self.spec.get("command")
        if not command:
            return {"hook_errors": [f"{self.plugin_name}: missing hook command"]}
        if not isinstance(command, (str, list)):
            return {"hook_errors": [f"{self.plugin_name}: hook command must be a string or list"]}
        timeout = float(self.spec.get("timeout", 30))
        env = {
            **os.environ,
            "PYCC_PLUGIN_NAME": self.plugin_name,
            "PYCC_PLUGIN_ROOT": str(self.plugin_root),
        }
        shell = isinstance(command, str)
        try:
            completed = subprocess.run(
                command if shell else [str(part) for part in command],
                cwd=self.plugin_root,
                input=json.dumps(payload, ensure_ascii=False),
                text=True,
                capture_output=True,
                timeout=timeout,
                shell=shell,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return {"hook_errors": [f"{self.plugin_name}: hook timed out after {timeout:g}s"]}
        except OSError as exc:
            return {"hook_errors": [f"{self.plugin_name}: {type(exc).__name__}: {exc}"]}
        updates: dict[str, Any] = {}
        if completed.stdout.strip():
            try:
                parsed = json.loads(completed.stdout)
                if isinstance(parsed, dict):
                    updates.update(parsed)
                else:
                    updates["hook_output"] = completed.stdout
            except json.JSONDecodeError:
                updates["hook_output"] = completed.stdout
        if completed.returncode != 0:
            updates.setdefault("hook_errors", []).append(
                f"{self.plugin_name}: hook exited {completed.returncode}: {completed.stderr.strip()}"
            )
        elif completed.stderr.strip():
            updates.setdefault("hook_warnings", []).append(f"{self.plugin_name}: {completed.stderr.strip()}")
        return updates or None


@dataclass
class HookManager:
    hooks: dict[str, list[HookFn]] = field(default_factory=dict)

    @classmethod
    def with_plugins(cls, project_paths: ProjectPaths, global_paths: GlobalPaths) -> HookManager:
        manager = cls()
        manager.load_plugins(project_paths, global_paths)
        return manager

    def register(self, event: str, fn: HookFn) -> None:
        self.hooks.setdefault(event, []).append(fn)

    def load_plugins(self, project_paths: ProjectPaths, global_paths: GlobalPaths) -> None:
        for plugin in PluginLoader(project_paths, global_paths).load():
            for event, specs in plugin.hook_specs().items():
                for spec in specs:
                    self.register(event, ScriptHook(plugin.name, plugin.root, spec))

    def emit(self, event: str, payload: dict[str, Any]) -> dict[str, Any]:
        current = dict(payload)
        for fn in self.hooks.get(event, []):
            try:
                result = fn(current)
                if result:
                    self._merge_updates(current, result)
            except Exception as exc:
                current.setdefault("hook_errors", []).append(f"{type(exc).__name__}: {exc}")
        return current

    @staticmethod
    def _merge_updates(current: dict[str, Any], updates: dict[str, Any]) -> None:
        for key, value in updates.items():
            if key in {"hook_errors", "hook_warnings"}:
                existing = current.setdefault(key, [])
                if not isinstance(existing, list):
                    existing = [existing]
                    current[key] = existing
                if isinstance(value, list):
                    existing.extend(value)
                else:
                    existing.append(value)
                continue
            if key == "hook_output" and key in current and current[key]:
                current[key] = f"{current[key]}\n{value}"
                continue
            current[key] = value
