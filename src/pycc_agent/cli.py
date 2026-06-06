from __future__ import annotations

import os
import shutil
import tempfile
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

import typer
from prompt_toolkit import PromptSession
from rich import box
from rich.console import Console
from rich.table import Table

from pycc_agent import __version__
from pycc_agent.commands import SlashCommandDispatcher
from pycc_agent.config import ConfigManager, EnvironmentConfig, ProviderConfig
from pycc_agent.environments import EnvironmentFactory
from pycc_agent.events import TranscriptEvent
from pycc_agent.models import ModelProviderError
from pycc_agent.runtime import AgentRuntime
from pycc_agent.runtime.transport import LocalSessionTransport
from pycc_agent.serde import json_dumps
from pycc_agent.sessions import (
    SessionAmbiguousError,
    SessionMetadata,
    SessionNotFoundError,
    SessionStore,
)
from pycc_agent.ui import rich_permission_prompt

console = Console(highlight=False)
app = typer.Typer(help="Python cc-like local coding agent.")
config_app = typer.Typer(help="Manage py-cc-agent configuration.")
provider_app = typer.Typer(help="Manage model providers.")
environment_app = typer.Typer(help="Manage execution environments.")
sessions_app = typer.Typer(help="Inspect session transcripts.")
config_app.add_typer(provider_app, name="provider")
config_app.add_typer(environment_app, name="environment")
app.add_typer(config_app, name="config")
app.add_typer(sessions_app, name="sessions")


def _config(cwd: Path | str = ".") -> ConfigManager:
    return ConfigManager.create(Path(cwd).resolve())


def _provider(config: ConfigManager):
    active = config.active_provider()
    if active is None:
        raise typer.BadParameter(
            "No provider configured. Run: pycc config provider add NAME MODEL --api-key-env KEY_ENV"
        )
    return _provider_from_config(active)


def _provider_from_config(active: ProviderConfig):
    from pycc_agent.models.litellm_provider import LiteLLMProvider
    return LiteLLMProvider(active)


def _run_prompt(
    prompt: str,
    *,
    cwd: Path,
    noninteractive: bool,
    resume_session: str | None = None,
    output_format: str = "text",
    permission_mode: str | None = None,
    add_dirs: list[Path] | None = None,
) -> None:
    config = _config(cwd)
    settings = config.load_project_settings()
    if permission_mode:
        allowed = {"default", "ask-all", "plan", "yolo", "deny-writes"}
        if permission_mode not in allowed:
            raise typer.BadParameter(f"permission-mode must be one of: {', '.join(sorted(allowed))}")
        settings = settings.model_copy(deep=True)
        settings.permission_mode = permission_mode
    if add_dirs:
        settings = settings.model_copy(deep=True)
        existing = list(settings.workspace_dirs)
        for path in add_dirs:
            resolved = str(path.expanduser().resolve())
            if resolved not in existing:
                existing.append(resolved)
        settings.workspace_dirs = existing
    store = _resolve_session_or_exit(config, resume_session) if resume_session else None
    runtime = AgentRuntime(
        cwd=cwd,
        model=_provider(config),
        config=config,
        session_store=store,
        settings=settings,
        permission_prompt=None if noninteractive else rich_permission_prompt,
    )
    result = runtime.run(prompt)
    payload = {
        "session_id": result.session_id,
        "result": result.result,
        "turns": result.turns,
        "cost": result.cost,
        "stopped_reason": result.stopped_reason,
    }
    if output_format == "json":
        console.file.write(json_dumps(payload) + "\n")
    elif output_format == "text":
        console.print(result.result)
        console.print(
            f"[dim]session={result.session_id} turns={result.turns} cost=${result.cost:.4f} stopped={result.stopped_reason}[/dim]"
        )
    else:
        raise typer.BadParameter("output must be one of: text, json")
    if result.stopped_reason != "completed":
        raise typer.Exit(code=1)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    prompt: Annotated[str | None, typer.Option("-p", "--print", help="Run a non-interactive prompt.")] = None,
    cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path("."),
    output: Annotated[str, typer.Option("--output", help="Output format for -p: text or json.")] = "text",
    resume_session: Annotated[
        str | None,
        typer.Option("--resume", help="Resume a session id, unique prefix, or latest before running -p."),
    ] = None,
    permission_mode: Annotated[
        str | None,
        typer.Option("--permission-mode", help="Temporary permission mode for -p: default, ask-all, plan, yolo, deny-writes."),
    ] = None,
    add_dir: Annotated[
        list[Path] | None,
        typer.Option("--add-dir", help="Temporary additional workspace directory for -p. Can be repeated."),
    ] = None,
    version: Annotated[bool, typer.Option("--version", help="Show version.")] = False,
) -> None:
    if version:
        console.print(__version__)
        raise typer.Exit()
    if ctx.invoked_subcommand is not None:
        return
    if prompt:
        _run_prompt(
            prompt,
            cwd=cwd,
            noninteractive=True,
            resume_session=resume_session,
            output_format=output,
            permission_mode=permission_mode,
            add_dirs=add_dir,
        )
        return
    if resume_session:
        _resume_interactive(cwd=cwd, session=resume_session)
        return
    interactive(cwd=cwd)


@app.command()
def interactive(cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path(".")) -> None:
    config = _config(cwd)
    runtime = AgentRuntime(
        cwd=cwd,
        model=_provider(config),
        config=config,
        permission_prompt=rich_permission_prompt,
        transport=RichStreamingTransport(console),
    )
    _interactive_loop(config=config, runtime=runtime)


def _interactive_loop(*, config: ConfigManager, runtime: AgentRuntime) -> None:
    session = PromptSession()

    def ask_user(question: str) -> str:
        console.print(f"[bold cyan]?[/bold cyan] {question}")
        return session.prompt("answer> ")

    runtime.ask_user = ask_user
    dispatcher = SlashCommandDispatcher(
        config=config,
        runtime=runtime,
        model_factory=_provider,
        permission_prompt=rich_permission_prompt,
    )
    console.print("[bold green]pycc[/bold green] ready. Type /exit to quit.")
    while True:
        text = session.prompt("> ").strip()
        if not text:
            continue
        command = dispatcher.dispatch(text)
        if command.handled:
            if command.clear_screen:
                console.clear()
            if command.message:
                console.print(command.message)
            if command.runtime is not None:
                runtime = command.runtime
                runtime.ask_user = ask_user
                runtime.transport = RichStreamingTransport(console)
                dispatcher.runtime = runtime
            if command.exit_requested:
                return
            continue
        result = runtime.run(text)
        if not _transport_printed_text(runtime.transport):
            console.print(result.result)


class RichStreamingTransport(LocalSessionTransport):
    def __init__(self, console: Console):
        super().__init__()
        self.console = console
        self._printed_text = False
        self._active_tools: dict[str, str] = {}

    def emit(self, event: str, payload: dict[str, Any]) -> None:
        super().emit(event, payload)
        if event == "model_start":
            model = payload.get("model") or "<unknown>"
            turn = payload.get("turn") or "?"
            self.console.print(f"[dim]model:[/dim] {model} turn={turn}")
            return
        if event == "model_delta":
            content = str(payload.get("content") or "")
            if content:
                self.console.file.write(content)
                self.console.file.flush()
                self._printed_text = True
            return
        if event == "model_stop" and self._printed_text:
            self.console.file.write("\n")
            self.console.file.flush()
            return
        if event == "tool_start":
            tool_call = payload.get("tool_call") or {}
            call_id = str(tool_call.get("id") or "")
            name = str(tool_call.get("name") or "<unknown>")
            if call_id:
                self._active_tools[call_id] = name
            details = self._tool_call_details(tool_call)
            suffix = f" {details}" if details else ""
            self.console.print(f"[dim]tool:[/dim] {name} running{suffix}")
            return
        if event == "permission_request":
            tool_call = payload.get("tool_call") or {}
            details = self._tool_call_details(tool_call)
            suffix = f" {details}" if details else ""
            self.console.print(
                f"[yellow]permission:[/yellow] {tool_call.get('name', '<unknown>')} "
                f"{payload.get('summary', '')}{suffix} ({payload.get('reason', 'permission required')})"
            )
            return
        if event == "tool_progress":
            tool_call = payload.get("tool_call") or {}
            stage = str(payload.get("stage") or "progress")
            detail = self._progress_details(payload)
            suffix = f" {detail}" if detail else ""
            self.console.print(f"[dim]tool progress:[/dim] {tool_call.get('name', '<unknown>')} stage={stage}{suffix}")
            return
        if event == "tool_result":
            tool_call = payload.get("tool_call") or {}
            result = payload.get("result") or {}
            call_id = str(tool_call.get("id") or "")
            if call_id:
                self._active_tools.pop(call_id, None)
            status = "ok" if result.get("ok", True) else "failed"
            details = self._tool_result_details(result)
            suffix = f" {details}" if details else ""
            preview = self._tool_failure_preview(result) if status == "failed" else ""
            self.console.print(
                f"[dim]tool {status}:[/dim] {tool_call.get('name', '<unknown>')}{suffix}{preview}"
            )
            return
        if event == "compact_start":
            self.console.print("[dim]compact:[/dim] started")
            return
        if event == "compact_finish":
            strategy = payload.get("extra", {}).get("summary_strategy") if isinstance(payload.get("extra"), dict) else None
            self.console.print(f"[dim]compact:[/dim] finished{f' strategy={strategy}' if strategy else ''}")
            return
        if event == "error":
            self.console.print(f"[red]error:[/red] {payload.get('category', 'unknown')} {payload.get('message', '')}")
            return
        if event == "cancelled":
            self.console.print(f"[yellow]cancelled:[/yellow] {payload.get('phase', 'unknown')}")

    @staticmethod
    def _tool_call_details(tool_call: dict[str, Any]) -> str:
        parts = []
        call_id = str(tool_call.get("id") or "")
        if call_id:
            parts.append(f"id={call_id}")
        data = tool_call.get("input") if isinstance(tool_call.get("input"), dict) else {}
        for key in ["command", "path", "file_path", "query", "pattern", "task_id"]:
            value = data.get(key)
            if value:
                parts.append(f"{key}={RichStreamingTransport._short(str(value), 120)}")
                break
        if tool_call.get("name") == "Patch" and data.get("dry_run"):
            parts.append("dry_run=true")
        return " ".join(parts)

    @staticmethod
    def _tool_result_details(result: dict[str, Any]) -> str:
        parts = []
        metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
        if metadata.get("risk"):
            parts.append(f"risk={metadata['risk']}")
        if metadata.get("duration_ms") is not None:
            parts.append(f"duration={metadata['duration_ms']}ms")
        if result.get("return_code") is not None:
            parts.append(f"code={result['return_code']}")
        if metadata.get("path"):
            parts.append(f"path={RichStreamingTransport._short(str(metadata['path']), 120)}")
        if metadata.get("files"):
            files = metadata["files"]
            if isinstance(files, list):
                parts.append("files=" + ",".join(str(item) for item in files[:4]))
        if metadata.get("additions") is not None or metadata.get("removals") is not None:
            parts.append(f"+{metadata.get('additions', 0)} -{metadata.get('removals', 0)}")
        if metadata.get("hunks"):
            parts.append(f"hunks={len(metadata['hunks'])}")
        if metadata.get("replacements") is not None:
            parts.append(f"replacements={metadata['replacements']}")
        if isinstance(metadata.get("diagnostics"), list):
            parts.append(f"diagnostics={len(metadata['diagnostics'])}")
        if isinstance(metadata.get("matches"), list):
            parts.append(f"matches={len(metadata['matches'])}")
        if result.get("truncated"):
            parts.append("truncated")
        if result.get("artifact_path"):
            parts.append(f"artifact={result['artifact_path']}")
        return " ".join(parts)

    @staticmethod
    def _progress_details(payload: dict[str, Any]) -> str:
        parts = []
        for key in ["decision", "reason", "phase", "error"]:
            if payload.get(key):
                parts.append(f"{key}={RichStreamingTransport._short(str(payload[key]), 120)}")
        if payload.get("ok") is not None:
            parts.append(f"ok={str(bool(payload['ok'])).lower()}")
        return " ".join(parts)

    @staticmethod
    def _tool_failure_preview(result: dict[str, Any]) -> str:
        content = str(result.get("content") or "").strip()
        if not content:
            return ""
        return f" error={RichStreamingTransport._short(content.splitlines()[0], 160)}"

    @staticmethod
    def _short(value: str, max_chars: int) -> str:
        normalized = " ".join(value.split())
        if len(normalized) <= max_chars:
            return normalized
        return normalized[: max_chars - 3] + "..."


def _transport_printed_text(transport: Any) -> bool:
    printed = bool(getattr(transport, "_printed_text", False))
    if printed:
        transport._printed_text = False
    return printed


@app.command()
def resume(
    session: Annotated[str, typer.Argument(help="Session id, prefix, or 'latest'.")] = "latest",
    cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path("."),
) -> None:
    _resume_interactive(cwd=cwd, session=session)


@app.command()
def compact(
    session: Annotated[str, typer.Argument(help="Session id, prefix, or 'latest'.")] = "latest",
    cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path("."),
    output_format: Annotated[str, typer.Option("--format", help="Output format: text or json.")] = "text",
) -> None:
    if output_format not in {"text", "json"}:
        raise typer.BadParameter("format must be one of: text, json")
    config = _config(cwd)
    store = _resolve_session_or_exit(config, session)
    runtime = AgentRuntime(
        cwd=cwd,
        model=_provider(config),
        config=config,
        session_store=store,
    )
    boundary = runtime.compact()
    payload = {
        "session_id": store.session_id,
        "path": str(store.path),
        "original_events": boundary.extra.get("original_events"),
        "remaining_events": boundary.extra.get("remaining_events"),
        "summary_strategy": boundary.extra.get("summary_strategy"),
        "compact_failures": boundary.extra.get("compact_failures"),
    }
    if output_format == "json":
        console.file.write(json_dumps(payload) + "\n")
        return
    console.print(
        f"[green]Compacted[/green] session {store.session_id}: "
        f"events={payload['original_events']} -> {payload['remaining_events']} "
        f"strategy={payload['summary_strategy']}"
    )


def _resume_interactive(*, cwd: Path, session: str) -> None:
    config = _config(cwd)
    store = _resolve_session_or_exit(config, session)
    runtime = AgentRuntime(
        cwd=cwd,
        model=_provider(config),
        config=config,
        session_store=store,
        permission_prompt=rich_permission_prompt,
        transport=RichStreamingTransport(console),
    )
    console.print(f"[green]Resumed session {store.session_id} with {len(runtime.messages)} events.[/green]")
    _interactive_loop(config=config, runtime=runtime)


@sessions_app.callback(invoke_without_command=True)
def sessions(
    ctx: typer.Context,
    cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path("."),
) -> None:
    if ctx.invoked_subcommand is not None:
        return
    _print_sessions(_config(cwd))


@sessions_app.command("show")
def sessions_show(
    session: Annotated[str, typer.Argument(help="Session id, prefix, or 'latest'.")] = "latest",
    cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path("."),
    limit: Annotated[int | None, typer.Option("--limit", help="Maximum events to display.")] = None,
    output_format: Annotated[str, typer.Option("--format", help="Output format: text or json.")] = "text",
) -> None:
    config = _config(cwd)
    store = _resolve_session_or_exit(config, session)
    events = store.load()
    if limit is not None:
        events = events[-max(limit, 0) :]
    metadata = store.load_metadata()
    if output_format == "json":
        payload = _session_export_payload(store, metadata, events)
        console.file.write(json_dumps(payload) + "\n")
        return
    if output_format != "text":
        raise typer.BadParameter("format must be one of: text, json")
    _print_session_events(store, metadata, events)


@sessions_app.command("export")
def sessions_export(
    session: Annotated[str, typer.Argument(help="Session id, prefix, or 'latest'.")] = "latest",
    cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path("."),
    output_format: Annotated[str, typer.Option("--format", help="Output format: jsonl, json, or markdown.")] = "jsonl",
    output: Annotated[Path | None, typer.Option("--output", help="Write export to a file.")] = None,
) -> None:
    config = _config(cwd)
    store = _resolve_session_or_exit(config, session)
    events = store.load()
    metadata = store.load_metadata()
    if output_format == "jsonl":
        rendered = "".join(event.model_dump_json() + "\n" for event in events)
    elif output_format == "json":
        rendered = json_dumps(_session_export_payload(store, metadata, events)) + "\n"
    elif output_format == "markdown":
        rendered = _render_session_markdown(store, metadata, events)
    else:
        raise typer.BadParameter("format must be one of: jsonl, json, markdown")
    _write_or_print(rendered, output)


@sessions_app.command("grep")
def sessions_grep(
    query: Annotated[str, typer.Argument(help="Case-insensitive text to search for.")],
    cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path("."),
    role: Annotated[str | None, typer.Option("--role", help="Filter by event role.")] = None,
    event_type: Annotated[str | None, typer.Option("--type", help="Filter by event type.")] = None,
    limit: Annotated[int, typer.Option("--limit", help="Maximum matching events.")] = 50,
    output_format: Annotated[str, typer.Option("--format", help="Output format: text or json.")] = "text",
) -> None:
    config = _config(cwd)
    matches = _grep_sessions(
        config,
        query=query,
        role=role,
        event_type=event_type,
        limit=max(limit, 0),
    )
    if output_format == "json":
        console.file.write(json_dumps({"query": query, "matches": matches}) + "\n")
        return
    if output_format != "text":
        raise typer.BadParameter("format must be one of: text, json")
    if not matches:
        console.print("[yellow]No matching session events.[/yellow]")
        return
    table = Table("Session", "#", "Role", "Type", "Excerpt", box=box.ASCII)
    for match in matches:
        table.add_row(
            match["session_id"],
            str(match["index"]),
            match["event"]["role"],
            match["event"]["type"],
            match["excerpt"],
        )
    console.print(table)


@sessions_app.command("stats")
def sessions_stats(
    session: Annotated[str, typer.Argument(help="Session id, prefix, or 'latest'.")] = "latest",
    cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path("."),
    output_format: Annotated[str, typer.Option("--format", help="Output format: text or json.")] = "text",
) -> None:
    config = _config(cwd)
    store = _resolve_session_or_exit(config, session)
    events = store.load()
    metadata = store.load_metadata()
    stats = _session_stats(store, metadata, events)
    if output_format == "json":
        console.file.write(json_dumps(stats) + "\n")
        return
    if output_format != "text":
        raise typer.BadParameter("format must be one of: text, json")
    table = Table("Metric", "Value", box=box.ASCII)
    for key in ["session_id", "events", "turns", "cost", "provider", "model", "environment", "cwd", "path"]:
        table.add_row(key, str(stats[key]))
    table.add_row("roles", ", ".join(f"{key}={value}" for key, value in stats["roles"].items()))
    table.add_row("types", ", ".join(f"{key}={value}" for key, value in stats["types"].items()))
    console.print(table)


@sessions_app.command("doctor")
def sessions_doctor(
    session: Annotated[str, typer.Argument(help="Session id, prefix, or 'latest'.")] = "latest",
    cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path("."),
    repair: Annotated[bool, typer.Option("--repair", help="Repair transcript before auditing.")] = False,
    output_format: Annotated[str, typer.Option("--format", help="Output format: text or json.")] = "text",
) -> None:
    config = _config(cwd)
    store = _resolve_session_or_exit(config, session)
    events = store.repair() if repair else store.load()
    issues = SessionStore.audit_protocol(events)
    payload = {
        "session_id": store.session_id,
        "path": str(store.path),
        "events": len(events),
        "ok": not issues,
        "repaired": repair,
        "issues": issues,
    }
    if output_format == "json":
        console.file.write(json_dumps(payload) + "\n")
        return
    if output_format != "text":
        raise typer.BadParameter("format must be one of: text, json")
    if not issues:
        console.print(f"[green]ok[/green] session {store.session_id}: no tool protocol issues")
        return
    console.print(f"[red]failed[/red] session {store.session_id}: {len(issues)} tool protocol issue(s)")
    for issue in issues:
        console.print(
            f"- #{issue.get('index')} {issue.get('type')} "
            f"{issue.get('tool_name') or issue.get('tool_call_id')}: {issue.get('reason')}"
        )
    raise typer.Exit(code=1)


@sessions_app.command("rename")
def sessions_rename(
    session: Annotated[str, typer.Argument(help="Session id, prefix, or 'latest'.")],
    new_id: Annotated[str, typer.Argument(help="New session id.")],
    cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path("."),
) -> None:
    config = _config(cwd)
    store = _resolve_session_or_exit(config, session)
    target = SessionStore(config.project_paths.sessions, session_id=_safe_session_id(new_id))
    if target.path.exists() or target.metadata_path.exists():
        raise typer.BadParameter(f"Target session already exists: {target.session_id}")
    store.path.rename(target.path)
    if store.metadata_path.exists():
        store.metadata_path.rename(target.metadata_path)
    target.update_metadata()
    console.print(f"[green]Renamed session {store.session_id} -> {target.session_id}[/green]")


@sessions_app.command("delete")
def sessions_delete(
    session: Annotated[str, typer.Argument(help="Session id, prefix, or 'latest'.")],
    cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path("."),
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Delete without confirmation.")] = False,
) -> None:
    config = _config(cwd)
    store = _resolve_session_or_exit(config, session)
    if not yes:
        raise typer.BadParameter("Refusing to delete without --yes")
    if store.path.exists():
        store.path.unlink()
    if store.metadata_path.exists():
        store.metadata_path.unlink()
    console.print(f"[green]Deleted session {store.session_id}[/green]")


@app.command()
def doctor(cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path(".")) -> None:
    config = _config(cwd)
    console.print(f"py-cc-agent {__version__}")
    console.print(f"Project: {config.project_paths.root}")
    console.print(f"Project state: {config.project_paths.state}")
    console.print(f"Global config: {config.global_paths.root}")
    console.print(f"Loaded env files: {', '.join(str(path) for path in config.env_files) or 'none'}")
    console.print(f"Environment: {EnvironmentFactory.describe(config.load_project_settings())}")
    provider = config.active_provider()
    console.print(f"Active provider: {provider.name + ' -> ' + provider.model if provider else 'none'}")
    for status, check, detail in _doctor_checks(config):
        console.print(f"[{status}] {check}: {detail}", markup=False)


@app.command("init")
def init_project(cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path(".")) -> None:
    config = _config(cwd)
    path = config.project_paths.root / "PYCC.md"
    if path.exists():
        console.print(f"[yellow]Already exists:[/yellow] {path}")
        return
    path.write_text(
        "# Project Instructions\n\n"
        "- Describe the project architecture, test commands, coding conventions, and safety notes here.\n"
        "- py-cc-agent loads this file into context automatically.\n"
        "- You can include another text file with `@relative/path.md` on its own line.\n",
        encoding="utf-8",
    )
    console.print(f"[green]Created {path}[/green]")


@provider_app.command("add")
def provider_add(
    name: str,
    model: str,
    base_url: Annotated[str | None, typer.Option("--base-url")] = None,
    api_key_env: Annotated[str | None, typer.Option("--api-key-env")] = None,
    context_window: Annotated[int | None, typer.Option("--context-window")] = None,
    max_output_tokens: Annotated[int | None, typer.Option("--max-output-tokens")] = None,
    input_cost_per_million: Annotated[float | None, typer.Option("--input-cost-per-million")] = None,
    output_cost_per_million: Annotated[float | None, typer.Option("--output-cost-per-million")] = None,
    supports_tool_calls: Annotated[bool, typer.Option("--tool-calls/--no-tool-calls")] = True,
    supports_thinking: Annotated[bool, typer.Option("--thinking/--no-thinking")] = False,
    supports_json_mode: Annotated[bool, typer.Option("--json-mode/--no-json-mode")] = False,
    activate: Annotated[bool, typer.Option("--activate/--no-activate")] = True,
) -> None:
    config = _config()
    config.upsert_provider(
        ProviderConfig(
            name=name,
            model=model,
            base_url=base_url,
            api_key_env=api_key_env,
            context_window=context_window,
            max_output_tokens=max_output_tokens,
            input_cost_per_million=input_cost_per_million,
            output_cost_per_million=output_cost_per_million,
            supports_tool_calls=supports_tool_calls,
            supports_thinking=supports_thinking,
            supports_json_mode=supports_json_mode,
        ),
        activate=activate,
    )
    console.print(f"[green]Saved provider {name}.[/green]")


@provider_app.command("deepseek")
def provider_deepseek(
    name: Annotated[str, typer.Option("--name", help="Provider name.")] = "deepseekv4pro",
    model: Annotated[str | None, typer.Option("--model", help="Model id without provider prefix.")] = None,
    base_url: Annotated[str | None, typer.Option("--base-url")] = None,
    api_key_env: Annotated[str, typer.Option("--api-key-env")] = "DEEPSEEK_API_KEY",
    cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory for .env loading.")] = Path("."),
) -> None:
    config = _config(cwd)
    resolved_model = model or os.environ.get("DEEPSEEK_MODEL") or "deepseek-v4-pro"
    resolved_base_url = base_url or os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
    config.upsert_provider(
        ProviderConfig(
            name=name,
            model=resolved_model,
            base_url=resolved_base_url,
            api_key_env=api_key_env,
            supports_tool_calls=True,
            supports_json_mode=True,
            context_window=64_000,
            tags=["deepseek"],
        ),
        activate=True,
    )
    active = config.active_provider()
    console.print(f"[green]Active provider: {active.name} -> {active.model}[/green]" if active else "[red]Failed to save provider.[/red]")


@provider_app.command("list")
def provider_list() -> None:
    providers = _config().load_providers()
    table = Table("Active", "Name", "Model", "Capabilities", "Cost / 1M", "Base URL", "API key env", box=box.ASCII)
    for name, provider in providers.providers.items():
        caps = []
        if provider.supports_tool_calls:
            caps.append("tools")
        if provider.supports_thinking:
            caps.append("thinking")
        if provider.supports_json_mode:
            caps.append("json")
        if provider.context_window:
            caps.append(f"ctx={provider.context_window}")
        cost = ""
        if provider.input_cost_per_million is not None or provider.output_cost_per_million is not None:
            cost = f"in={provider.input_cost_per_million or 0:g} out={provider.output_cost_per_million or 0:g}"
        table.add_row(
            "*" if providers.active == name else "",
            name,
            provider.model,
            ", ".join(caps),
            cost,
            provider.base_url or "",
            provider.api_key_env or "",
        )
    console.print(table)


@provider_app.command("use")
def provider_use(name: str) -> None:
    config = _config()
    providers = config.load_providers()
    if name not in providers.providers:
        raise typer.BadParameter(f"Unknown provider: {name}")
    providers.active = name
    config.save_providers(providers)
    console.print(f"[green]Active provider: {name}[/green]")


@provider_app.command("remove")
def provider_remove(name: str) -> None:
    config = _config()
    providers = config.load_providers()
    providers.providers.pop(name, None)
    if providers.active == name:
        providers.active = next(iter(providers.providers), None)
    config.save_providers(providers)
    console.print(f"[green]Removed provider: {name}[/green]")


@provider_app.command("test")
def provider_test(
    name: Annotated[str | None, typer.Argument(help="Provider name. Defaults to active provider.")] = None,
    prompt: Annotated[str, typer.Option("--prompt", help="Smoke-test prompt.")] = "Reply with ok.",
    output: Annotated[str, typer.Option("--output", help="Output format: text or json.")] = "text",
    include_tools: Annotated[bool, typer.Option("--tools/--no-tools", help="Send a minimal tool schema when supported.")] = True,
    tool_smoke: Annotated[bool, typer.Option("--tool-smoke", help="Send a prior assistant/tool exchange to validate tool protocol.")] = False,
    resume_repair_smoke: Annotated[
        bool,
        typer.Option("--resume-repair-smoke", help="Repair a damaged transcript before sending it to the provider."),
    ] = False,
    cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path("."),
) -> None:
    if output not in {"text", "json"}:
        raise typer.BadParameter("output must be one of: text, json")
    config = _config(cwd)
    providers = config.load_providers()
    provider_config = providers.providers.get(name) if name else config.active_provider()
    if provider_config is None:
        target = name or "active provider"
        raise typer.BadParameter(f"Unknown or missing provider: {target}")
    provider = _provider_from_config(provider_config)
    tools = [_provider_test_tool_schema()] if include_tools and provider_config.supports_tool_calls else []
    messages = [TranscriptEvent(role="user", content=prompt)]
    if resume_repair_smoke:
        with tempfile.TemporaryDirectory(prefix="provider-repair-smoke-", dir=config.project_paths.state) as temp_dir:
            store = SessionStore(Path(temp_dir), session_id="broken")
            tool_call = {
                "id": "pycc_provider_repair_call",
                "name": "PyccProviderSmokeTest",
                "input": {"ok": True},
            }
            store.append(TranscriptEvent(role="user", content="Start damaged transcript."))
            store.append(TranscriptEvent(role="assistant", content="", extra={"tool_calls": [tool_call]}))
            store.append(TranscriptEvent(role="user", content=prompt))
            messages = store.repair()
    elif tool_smoke:
        tool_call = {
            "id": "pycc_provider_smoke_call",
            "name": "PyccProviderSmokeTest",
            "input": {"ok": True},
        }
        messages = [
            TranscriptEvent(role="user", content="Call the smoke-test tool."),
            TranscriptEvent(role="assistant", content="", extra={"tool_calls": [tool_call]}),
            TranscriptEvent(
                role="tool",
                content='{"ok": true}',
                extra={"tool_call_id": "pycc_provider_smoke_call", "tool_name": "PyccProviderSmokeTest"},
            ),
            TranscriptEvent(role="user", content=prompt),
        ]
    try:
        response = provider.query(messages, tools)
    except ModelProviderError as exc:
        payload = {
            "ok": False,
            "provider": provider_config.name,
            "model": provider_config.model,
            "category": exc.category,
            "retryable": exc.retryable,
            "error": str(exc),
        }
        _print_provider_test_payload(payload, output=output)
        raise typer.Exit(code=1) from exc
    payload = {
        "ok": True,
        "provider": provider_config.name,
        "model": provider_config.model,
        "content": response.content[:500],
        "tool_calls": [call.name for call in response.tool_calls],
        "usage": response.usage,
        "cost": response.cost,
        "tool_smoke": tool_smoke,
        "resume_repair_smoke": resume_repair_smoke,
        "message_count": len(messages),
    }
    _print_provider_test_payload(payload, output=output)


@environment_app.command("list")
def environment_list(cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path(".")) -> None:
    config = _config(cwd)
    settings = config.load_project_settings()
    table = Table("Active", "Name", "Type", "Target", box=box.ASCII)
    if "local" not in settings.environments:
        table.add_row("*" if settings.default_environment == "local" else "", "local", "local", str(config.project_paths.root))
    for name, spec in sorted(settings.environments.items()):
        target = spec.image or spec.host or spec.cwd or ""
        table.add_row("*" if settings.default_environment == name else "", name, spec.type, target)
    console.print(table)


@environment_app.command("use")
def environment_use(
    name: str,
    cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path("."),
) -> None:
    config = _config(cwd)
    settings = config.load_project_settings()
    if name != "local" and name not in settings.environments:
        raise typer.BadParameter(f"Unknown environment: {name}")
    settings.default_environment = name
    config.save_project_settings(settings)
    console.print(f"[green]Active environment: {EnvironmentFactory.describe(settings)}[/green]")


@environment_app.command("add-local")
def environment_add_local(
    name: str,
    env_cwd: Annotated[str | None, typer.Option("--env-cwd")] = None,
    timeout: Annotated[int, typer.Option("--timeout")] = 60,
    cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path("."),
    activate: Annotated[bool, typer.Option("--activate/--no-activate")] = True,
) -> None:
    config = _config(cwd)
    settings = config.load_project_settings()
    settings.environments[name] = EnvironmentConfig(type="local", cwd=env_cwd, timeout=timeout)
    if activate:
        settings.default_environment = name
    config.save_project_settings(settings)
    console.print(f"[green]Saved environment: {name}[/green]")


@environment_app.command("add-docker")
def environment_add_docker(
    name: str,
    image: str,
    env_cwd: Annotated[str, typer.Option("--env-cwd")] = "/workspace",
    executable: Annotated[str, typer.Option("--executable")] = "docker",
    timeout: Annotated[int, typer.Option("--timeout")] = 60,
    run_arg: Annotated[list[str] | None, typer.Option("--run-arg")] = None,
    cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path("."),
    activate: Annotated[bool, typer.Option("--activate/--no-activate")] = True,
) -> None:
    config = _config(cwd)
    settings = config.load_project_settings()
    settings.environments[name] = EnvironmentConfig(
        type="docker",
        image=image,
        cwd=env_cwd,
        executable=executable,
        timeout=timeout,
        run_args=run_arg or [],
    )
    if activate:
        settings.default_environment = name
    config.save_project_settings(settings)
    console.print(f"[green]Saved environment: {name}[/green]")


@environment_app.command("add-ssh")
def environment_add_ssh(
    name: str,
    host: str,
    env_cwd: Annotated[str, typer.Option("--env-cwd")] = "~",
    timeout: Annotated[int, typer.Option("--timeout")] = 60,
    ssh_arg: Annotated[list[str] | None, typer.Option("--ssh-arg")] = None,
    cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path("."),
    activate: Annotated[bool, typer.Option("--activate/--no-activate")] = True,
) -> None:
    config = _config(cwd)
    settings = config.load_project_settings()
    settings.environments[name] = EnvironmentConfig(
        type="ssh",
        host=host,
        cwd=env_cwd,
        timeout=timeout,
        ssh_args=ssh_arg or [],
    )
    if activate:
        settings.default_environment = name
    config.save_project_settings(settings)
    console.print(f"[green]Saved environment: {name}[/green]")


@environment_app.command("remove")
def environment_remove(
    name: str,
    cwd: Annotated[Path, typer.Option("--cwd", help="Workspace directory.")] = Path("."),
) -> None:
    config = _config(cwd)
    settings = config.load_project_settings()
    settings.environments.pop(name, None)
    if settings.default_environment == name:
        settings.default_environment = "local"
    config.save_project_settings(settings)
    console.print(f"[green]Removed environment: {name}[/green]")


def _resolve_session_or_exit(config: ConfigManager, query: str | None) -> SessionStore:
    try:
        return SessionStore.resolve(config.project_paths.sessions, query)
    except SessionNotFoundError as exc:
        console.print(f"[red]Session not found:[/red] {exc.query}")
        raise typer.Exit(code=1) from exc
    except SessionAmbiguousError as exc:
        console.print(f"[red]Session prefix is ambiguous:[/red] {exc.query}")
        console.print("Matches: " + ", ".join(exc.matches))
        raise typer.Exit(code=1) from exc


def _safe_session_id(value: str) -> str:
    safe = "".join(char if char.isalnum() or char in {"-", "_"} else "-" for char in value).strip("-_")
    if not safe:
        raise typer.BadParameter("Session id must contain at least one alphanumeric character")
    return safe


def _event_to_dict(event: TranscriptEvent) -> dict[str, Any]:
    return event.model_dump(mode="json")


def _event_excerpt(event: TranscriptEvent, max_chars: int = 180) -> str:
    text = _event_search_text(event).replace("\r", " ").replace("\n", " ")
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def _event_search_text(event: TranscriptEvent) -> str:
    parts = [event.role, event.type, str(event.content)]
    if event.extra:
        parts.append(json_dumps(event.extra))
    return " ".join(parts)


def _session_export_payload(
    store: SessionStore,
    metadata: SessionMetadata,
    events: list[TranscriptEvent],
) -> dict[str, Any]:
    return {
        "session_id": store.session_id,
        "path": str(store.path),
        "metadata_path": str(store.metadata_path),
        "metadata": asdict(metadata),
        "events": [_event_to_dict(event) for event in events],
    }


def _print_session_events(
    store: SessionStore,
    metadata: SessionMetadata,
    events: list[TranscriptEvent],
) -> None:
    console.print(f"[bold]Session[/bold] {store.session_id}")
    console.print(
        f"events={len(events)} stored_events={metadata.events} turns={metadata.turns} "
        f"cost=${metadata.cost:.4f} model={'/'.join(part for part in [metadata.provider, metadata.model] if part)}"
    )
    if metadata.cwd:
        console.print(f"cwd={metadata.cwd}")
    for index, event in enumerate(events, start=1):
        ts = datetime.fromtimestamp(event.ts).strftime("%Y-%m-%d %H:%M:%S") if event.ts else ""
        line = f"{index}. {ts} {event.role}/{event.type} {_event_excerpt(event, max_chars=220)}"
        console.print(line, markup=False, soft_wrap=True)


def _render_session_markdown(
    store: SessionStore,
    metadata: SessionMetadata,
    events: list[TranscriptEvent],
) -> str:
    lines = [
        f"# Session {store.session_id}",
        "",
        f"- Path: `{store.path}`",
        f"- Events: {len(events)}",
        f"- Turns: {metadata.turns}",
        f"- Cost: ${metadata.cost:.4f}",
        f"- Model: {'/'.join(part for part in [metadata.provider, metadata.model] if part)}",
        f"- Environment: {metadata.environment}",
        f"- Cwd: `{metadata.cwd}`",
        "",
    ]
    for index, event in enumerate(events, start=1):
        ts = datetime.fromtimestamp(event.ts).strftime("%Y-%m-%d %H:%M:%S") if event.ts else ""
        lines.extend(
            [
                f"## {index}. {event.role}/{event.type}",
                "",
                f"- Time: {ts}",
                f"- Event id: `{event.id}`",
                "",
                "```text",
                str(event.content),
                "```",
                "",
            ]
        )
        if event.extra:
            lines.extend(["```json", json_dumps(event.extra), "```", ""])
    return "\n".join(lines)


def _write_or_print(text: str, output: Path | None) -> None:
    if output is None:
        console.file.write(text)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    console.print(f"[green]Wrote {output}[/green]")


def _grep_sessions(
    config: ConfigManager,
    *,
    query: str,
    role: str | None,
    event_type: str | None,
    limit: int,
) -> list[dict[str, Any]]:
    needle = query.casefold()
    matches: list[dict[str, Any]] = []
    for info in SessionStore.list_sessions(config.project_paths.sessions):
        store = SessionStore(config.project_paths.sessions, session_id=info.session_id)
        for index, event in enumerate(store.load(), start=1):
            if role and event.role != role:
                continue
            if event_type and event.type != event_type:
                continue
            if needle not in _event_search_text(event).casefold():
                continue
            matches.append(
                {
                    "session_id": info.session_id,
                    "path": str(store.path),
                    "index": index,
                    "event": _event_to_dict(event),
                    "excerpt": _event_excerpt(event),
                }
            )
            if len(matches) >= limit:
                return matches
    return matches


def _session_stats(
    store: SessionStore,
    metadata: SessionMetadata,
    events: list[TranscriptEvent],
) -> dict[str, Any]:
    roles = Counter(event.role for event in events)
    types = Counter(event.type for event in events)
    return {
        "session_id": store.session_id,
        "path": str(store.path),
        "metadata_path": str(store.metadata_path),
        "events": len(events),
        "metadata_events": metadata.events,
        "turns": metadata.turns,
        "cost": metadata.cost,
        "provider": metadata.provider,
        "model": metadata.model,
        "environment": metadata.environment,
        "permission_mode": metadata.permission_mode,
        "cwd": metadata.cwd,
        "task_id": metadata.task_id,
        "parent_session_id": metadata.parent_session_id,
        "agent_type": metadata.agent_type,
        "stopped_reason": metadata.stopped_reason,
        "roles": dict(sorted(roles.items())),
        "types": dict(sorted(types.items())),
    }


def _print_sessions(config: ConfigManager) -> None:
    console.print("[bold]Sessions[/bold]")
    for info in SessionStore.list_sessions(config.project_paths.sessions):
        updated = datetime.fromtimestamp(info.updated_at).strftime("%Y-%m-%d %H:%M:%S") if info.updated_at else ""
        last = f"{info.last_role}/{info.last_type}: {info.last_content}" if info.last_role else ""
        model = "/".join(part for part in [info.provider, info.model] if part)
        console.print(
            f"{info.session_id} events={info.events} updated={updated} cost=${info.cost:.4f} "
            f"model={model} env={info.environment} stopped={info.stopped_reason} last={last} cwd={info.cwd}",
            markup=False,
            soft_wrap=True,
        )


def _provider_test_tool_schema() -> dict:
    return {
        "type": "function",
        "function": {
            "name": "PyccProviderSmokeTest",
            "description": "A no-op schema used to validate provider tool-call compatibility.",
            "parameters": {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
            },
        },
    }


def _print_provider_test_payload(payload: dict, *, output: str) -> None:
    if output == "json":
        console.file.write(json_dumps(payload) + "\n")
        return
    if payload["ok"]:
        console.print(
            f"[green]ok[/green] {payload['provider']} -> {payload['model']} "
            f"cost=${payload['cost']:.4f}"
        )
        if payload["usage"]:
            console.print(f"usage: {payload['usage']}")
        if payload["tool_calls"]:
            console.print(f"tool calls: {', '.join(payload['tool_calls'])}")
        if payload["content"]:
            console.print(payload["content"])
        return
    console.print(
        f"[red]failed[/red] {payload['provider']} -> {payload['model']} "
        f"category={payload['category']} retryable={payload['retryable']}"
    )
    console.print(payload["error"])


def _doctor_checks(config: ConfigManager) -> list[tuple[str, str, str]]:
    checks: list[tuple[str, str, str]] = []
    checks.append(("ok" if config.global_paths.root.drive.upper() == "D:" else "warn", "global root", str(config.global_paths.root)))
    checks.append(("ok", "project state", str(config.project_paths.state)))
    checks.append(("ok" if config.env_files else "warn", "env files", ", ".join(str(path) for path in config.env_files) or "none"))
    provider = config.active_provider()
    if provider is None:
        checks.append(("warn", "provider", "No active provider configured."))
    else:
        key_status = "inline key" if provider.api_key else provider.api_key_env or "no key configured"
        if provider.api_key_env and provider.resolved_api_key() is None:
            checks.append(("warn", "provider key", f"{provider.api_key_env} is not set"))
        else:
            checks.append(("ok", "provider", f"{provider.name} -> {provider.model} ({key_status})"))
    settings = config.load_project_settings()
    checks.append(("ok", "permissions", settings.permission_mode))
    checks.append(("ok", "workspace dirs", ", ".join(settings.workspace_dirs) or "<project only>"))
    checks.append(("ok", "environment", EnvironmentFactory.describe(settings)))
    for name in ["PIP_CACHE_DIR", "RUFF_CACHE_DIR", "PYTEST_CACHE_DIR", "PYTHONPYCACHEPREFIX", "TMP", "TEMP"]:
        value = os.environ.get(name, "")
        checks.append(("ok" if value.upper().startswith("D:") else "warn", name, value or "unset"))
    checks.append(("ok" if shutil.which("rg") else "warn", "rg", shutil.which("rg") or "not found"))
    checks.append(("ok" if shutil.which("git") else "warn", "git", shutil.which("git") or "not found"))
    if provider and provider.is_deepseek:
        checks.append(("ok" if os.environ.get("DEEPSEEK_API_KEY") else "warn", "deepseek key", "DEEPSEEK_API_KEY set" if os.environ.get("DEEPSEEK_API_KEY") else "DEEPSEEK_API_KEY missing"))
        checks.append(("ok", "deepseek base url", provider.base_url or "default"))
    c_cache_hits = _c_drive_cache_hits()
    checks.append(("warn" if c_cache_hits else "ok", "C cache scan", ", ".join(c_cache_hits) if c_cache_hits else "no pycc/ruff/pytest pip cache hits"))
    if config.project_paths.mcp.exists() or config.global_paths.mcp.exists():
        checks.append(("ok", "mcp config", "configured"))
    else:
        checks.append(("ok", "mcp config", "none"))
    return checks


def _c_drive_cache_hits() -> list[str]:
    candidates = [
        Path.home() / ".py-cc-agent",
        Path.home() / ".cache" / "py-cc-agent",
        Path(os.environ.get("LOCALAPPDATA", "")) / "py-cc-agent",
        Path(os.environ.get("LOCALAPPDATA", "")) / "ruff",
        Path(os.environ.get("LOCALAPPDATA", "")) / "pip" / "Cache",
    ]
    return [str(path) for path in candidates if str(path).upper().startswith("C:") and path.exists()]


if __name__ == "__main__":
    app()
