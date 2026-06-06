from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pycc_agent.config import PermissionRule, ProjectSettings
from pycc_agent.events import ToolCall
from pycc_agent.shell import analyze_bash_command, analyze_powershell_command
from pycc_agent.tools import ToolRegistry
from pycc_agent.tools.patch_utils import summarize_patch

PermissionMode = Literal["default", "ask-all", "plan", "yolo", "deny-writes"]
PermissionDecision = Literal["allow", "ask", "deny"]


@dataclass(frozen=True)
class PermissionResult:
    decision: PermissionDecision
    reason: str


class PermissionManager:
    def __init__(
        self,
        settings: ProjectSettings,
        *,
        project_root: Path | str | None = None,
        session_rules: list[PermissionRule] | None = None,
    ):
        self.settings = settings
        self.project_root = Path(project_root).resolve() if project_root is not None else None
        self.session_rules = [] if session_rules is None else session_rules

    def decide(self, call: ToolCall, registry: ToolRegistry) -> PermissionResult:
        tool = registry.get(call.name)
        summary = f"{call.name}:{tool.permission_summary(call.input)}"

        if self._matches(summary, self.settings.always_deny):
            return PermissionResult("deny", "Matched project deny rule")
        if not tool.is_readonly(call.input) and self._path_outside_workspace(call):
            return PermissionResult("deny", "Path is outside the configured workspace allowlist")
        for rule in self.session_rules:
            if self._rule_matches(rule, call, summary):
                return PermissionResult(rule.decision, rule.reason)
        for rule in self.settings.permission_rules:
            if self._rule_matches(rule, call, summary):
                return PermissionResult(rule.decision, rule.reason)
        if self._matches(summary, self.settings.always_allow):
            return PermissionResult("allow", "Matched project allow rule")
        if self._matches(summary, self.settings.always_ask):
            return PermissionResult("ask", "Matched project ask rule")

        mode = self.settings.permission_mode
        if mode == "yolo":
            return PermissionResult("allow", "YOLO mode")
        if mode == "ask-all":
            return PermissionResult("ask", "ask-all mode")
        if mode == "deny-writes" and not tool.is_readonly(call.input):
            return PermissionResult("deny", "deny-writes mode")
        if mode == "plan":
            if call.name == "ExitPlanMode":
                return PermissionResult("allow", "ExitPlanMode leaves plan mode")
            return PermissionResult("deny", "plan mode only allows ExitPlanMode")

        if tool.is_readonly(call.input):
            return PermissionResult("allow", "Read-only tool")
        if tool.is_destructive(call.input):
            return PermissionResult("ask", "Destructive operation")
        return PermissionResult("ask", "Write or state-changing operation")

    @staticmethod
    def _matches(summary: str, patterns: list[str]) -> bool:
        return any(fnmatch.fnmatch(summary, pattern) for pattern in patterns)

    @staticmethod
    def _rule_matches(rule: PermissionRule, call: ToolCall, summary: str) -> bool:
        if not fnmatch.fnmatch(call.name, rule.tool):
            return False
        if rule.mode:
            # Mode-scoped rules are reserved for future policy UIs; they only match
            # when callers pass the mode in the tool input metadata.
            mode = str(call.input.get("_permission_mode") or "")
            if not mode or not fnmatch.fnmatch(mode, rule.mode):
                return False
        if rule.summary and not fnmatch.fnmatch(summary, rule.summary):
            return False
        if rule.path:
            paths = PermissionManager._call_paths(call, include_shell=True)
            if not paths or not any(fnmatch.fnmatch(path, rule.path) for path in paths):
                return False
        if rule.command:
            command = str(call.input.get("command") or "")
            if not command or not fnmatch.fnmatch(command, rule.command):
                return False
        return True

    def _path_outside_workspace(self, call: ToolCall) -> bool:
        raw_paths = self._call_paths(call, include_shell=call.name in {"Bash", "PowerShell"})
        if not raw_paths or self.project_root is None:
            return False
        roots = [self.project_root, *(Path(item).expanduser().resolve() for item in self.settings.workspace_dirs)]
        for raw_path in raw_paths:
            try:
                path = Path(str(raw_path)).expanduser()
                if not path.is_absolute():
                    path = self.project_root / path
                resolved = path.resolve()
            except OSError:
                continue
            if not any(self._is_relative_to(resolved, root) for root in roots):
                return True
        return False

    @staticmethod
    def _call_paths(call: ToolCall, *, include_shell: bool = False) -> list[str]:
        paths = []
        for key in ["path", "file_path", "target", "destination"]:
            value = call.input.get(key)
            if value:
                paths.append(str(value))
        if call.name == "Patch":
            patch = str(call.input.get("patch") or "")
            paths.extend(summarize_patch(patch).files)
        if include_shell and call.name in {"Bash", "PowerShell"}:
            command = str(call.input.get("command") or "")
            analysis = analyze_powershell_command(command) if call.name == "PowerShell" else analyze_bash_command(command)
            paths.extend(analysis.write_paths)
        return list(dict.fromkeys(path for path in paths if path))

    @staticmethod
    def _is_relative_to(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    @staticmethod
    def remember_rule(call: ToolCall, summary: str, decision: PermissionDecision) -> PermissionRule:
        if call.name in {"Bash", "PowerShell"}:
            command = str(call.input.get("command") or "")
            analysis = analyze_powershell_command(command) if call.name == "PowerShell" else analyze_bash_command(command)
            prefix = analysis.command_prefixes[0] if analysis.command_prefixes else command
            return PermissionRule(
                decision=decision,
                tool=call.name,
                command=f"{prefix}*" if prefix and prefix != command else command,
                reason=f"remembered {decision} decision",
            )
        if "path" in call.input:
            return PermissionRule(
                decision=decision,
                tool=call.name,
                path=str(call.input["path"]),
                reason=f"remembered {decision} decision",
            )
        return PermissionRule(
            decision=decision,
            tool=call.name,
            summary=summary,
            reason=f"remembered {decision} decision",
        )
