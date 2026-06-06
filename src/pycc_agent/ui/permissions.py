from __future__ import annotations

from rich.console import Console
from rich.panel import Panel

from pycc_agent.events import ToolCall
from pycc_agent.tools.patch_utils import summarize_patch
from pycc_agent.tools.safety import classify_command_risk, command_permission_summary

console = Console(highlight=False)


def rich_permission_prompt(call: ToolCall, summary: str) -> str:
    console.print(
        Panel.fit(
            f"[bold]{call.name}[/bold]\n\n{summary}\n\n{_permission_details(call)}\n\n"
            "[dim]Enter=approve once, session=allow this session, always=remember allow, "
            "deny=reject once, deny session=deny this session, never=remember deny.[/dim]",
            title="Permission Request",
            border_style="yellow",
        )
    )
    value = input("> ").strip().lower()
    return _parse_permission_response(value)


def _parse_permission_response(value: str) -> str:
    normalized = value.strip().lower()
    if normalized in {"", "y", "yes", "allow", "approve", "allow once", "approve once", "once"}:
        return "allow"
    if normalized in {"a", "always", "allow always", "approve always"}:
        return "allow_always"
    if normalized in {"s", "session", "allow session", "approve session"}:
        return "allow_session"
    if normalized in {"d", "deny", "reject", "no", "deny once", "reject once"}:
        return "deny"
    if normalized in {"ds", "deny session", "reject session"}:
        return "deny_session"
    if normalized in {"n", "never", "deny always", "deny_always"}:
        return "deny_always"
    return "deny"


def _permission_details(call: ToolCall) -> str:
    lines = [f"risk: {_risk_level(call)}"]
    if command := call.input.get("command"):
        lines.append(f"command: {command}")
        shell = "powershell" if call.name == "PowerShell" else "bash"
        lines.append(command_permission_summary(str(command), shell=shell).splitlines()[-1])
    if path := call.input.get("path") or call.input.get("file_path"):
        lines.append(f"path: {path}")
    if call.name == "Write":
        content = str(call.input.get("content") or "")
        lines.append(f"write: {len(content)} chars")
        lines.extend(_preview_lines(content, label="new content"))
    elif call.name == "Edit":
        old = str(call.input.get("old") or "")
        new = str(call.input.get("new") or "")
        lines.append(f"edit: -{len(old)} chars +{len(new)} chars")
        lines.extend(_preview_lines(old, label="old"))
        lines.extend(_preview_lines(new, label="new"))
    elif call.name == "MultiEdit":
        edits = list(call.input.get("edits") or [])
        lines.append(f"edits: {len(edits)}")
        for index, edit in enumerate(edits[:5], 1):
            old = str(edit.get("old") or "")
            new = str(edit.get("new") or "")
            lines.append(f"  {index}. -{len(old)} +{len(new)} replace_all={bool(edit.get('replace_all'))}")
            lines.extend(f"    {line}" for line in _preview_lines(new, label="new", limit=1))
        if len(edits) > 5:
            lines.append(f"  [... {len(edits) - 5} more edits ...]")
    elif call.name == "Patch":
        patch = str(call.input.get("patch") or "")
        summary = summarize_patch(patch)
        lines.append(f"patch: +{summary.additions} -{summary.removals} dry_run={bool(call.input.get('dry_run'))}")
        if summary.files:
            lines.append("files: " + ", ".join(summary.files[:8]))
        if summary.hunks:
            lines.append("hunks: " + "; ".join(summary.hunks[:4]))
    elif call.name == "Diff":
        lines.append(f"diff mode: {call.input.get('mode') or 'summary'}")
    elif call.name == "Diagnostics":
        lines.append(f"diagnostics path: {call.input.get('path') or '.'}")
    return "\n".join(lines)


def _preview_lines(text: str, *, label: str, limit: int = 3, max_chars: int = 120) -> list[str]:
    if not text:
        return []
    raw_lines = text.splitlines() or [text]
    preview = [f"{label} preview:"]
    for line in raw_lines[:limit]:
        normalized = line.strip()
        if len(normalized) > max_chars:
            normalized = normalized[: max_chars - 3] + "..."
        preview.append(f"  {normalized}")
    if len(raw_lines) > limit:
        preview.append(f"  [... {len(raw_lines) - limit} more lines ...]")
    return preview


def _risk_level(call: ToolCall) -> str:
    if call.name in {"Read", "LS", "Grep", "Glob", "TaskList", "TaskOutput", "AskUser", "Diff", "Diagnostics", "FileOutline", "MemorySearch"}:
        return "readonly"
    if call.name == "Patch" and call.input.get("dry_run"):
        return "readonly"
    if call.name in {"Write", "Edit", "MultiEdit", "Patch"}:
        return "write"
    if call.name in {"Bash", "PowerShell"}:
        return classify_command_risk(str(call.input.get("command") or ""))
    return "state-changing"
