from __future__ import annotations

import json
import os
import subprocess
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pycc_agent.agents import AgentDefinitionLoader
from pycc_agent.config import ConfigManager, PermissionRule
from pycc_agent.context import MemoryStore
from pycc_agent.environments import EnvironmentFactory
from pycc_agent.extensions import Plugin, PluginLoader, SkillLoader
from pycc_agent.models import ModelProvider
from pycc_agent.permissions import PermissionManager
from pycc_agent.runtime import AgentRuntime
from pycc_agent.serde import read_yaml
from pycc_agent.sessions import SessionAmbiguousError, SessionNotFoundError, SessionStore
from pycc_agent.tasks import TodoStore

ModelFactory = Callable[[ConfigManager], ModelProvider]


@dataclass
class SlashCommandResult:
    handled: bool
    message: str = ""
    exit_requested: bool = False
    clear_screen: bool = False
    runtime: AgentRuntime | None = None


class SlashCommandDispatcher:
    def __init__(
        self,
        *,
        config: ConfigManager,
        runtime: AgentRuntime,
        model_factory: ModelFactory,
        permission_prompt: Any = None,
    ):
        self.config = config
        self.runtime = runtime
        self.model_factory = model_factory
        self.permission_prompt = permission_prompt

    def dispatch(self, text: str) -> SlashCommandResult:
        if text.startswith("#"):
            return self._quick_memory(text)
        if not text.startswith("/"):
            return SlashCommandResult(handled=False)
        command, args = self._parse(text)
        handlers = {
            "help": self._help,
            "?": self._help,
            "exit": self._exit,
            "quit": self._exit,
            "clear": self._clear,
            "sessions": self._sessions,
            "resume": self._resume,
            "rewind": self._rewind,
            "compact": self._compact,
            "model": self._model,
            "permissions": self._permissions,
            "mcp": self._mcp,
            "skills": self._skills,
            "plugins": self._plugins,
            "agents": self._agents,
            "tasks": self._tasks,
            "todo": self._todos,
            "todos": self._todos,
            "memory": self._memory,
            "environment": self._environment,
            "env": self._environment,
            "doctor": self._doctor,
            "init": self._init,
        }
        handler = handlers.get(command)
        if handler is None:
            plugin_result = self._plugin_command(command, args)
            if plugin_result is not None:
                return plugin_result
            return SlashCommandResult(
                handled=True,
                message=f"Unknown command: /{command}\n\n{self._help_text()}",
            )
        return handler(args)

    @staticmethod
    def _parse(text: str) -> tuple[str, list[str]]:
        parts = text[1:].strip().split()
        if not parts:
            return "help", []
        return parts[0].lower(), parts[1:]

    def _help(self, args: list[str]) -> SlashCommandResult:
        return SlashCommandResult(handled=True, message=self._help_text())

    def _exit(self, args: list[str]) -> SlashCommandResult:
        return SlashCommandResult(handled=True, exit_requested=True)

    def _clear(self, args: list[str]) -> SlashCommandResult:
        return SlashCommandResult(handled=True, clear_screen=True)

    def _sessions(self, args: list[str]) -> SlashCommandResult:
        if args:
            command = args[0]
            if command == "show":
                return self._sessions_show(args[1:])
            if command == "export":
                return self._sessions_export(args[1:])
            if command == "grep":
                return self._sessions_grep(args[1:])
            if command == "stats":
                return self._sessions_stats(args[1:])
            if command == "doctor":
                return self._sessions_doctor(args[1:])
            if command == "rename":
                return self._sessions_rename(args[1:])
            if command == "delete":
                return self._sessions_delete(args[1:])
            return SlashCommandResult(
                handled=True,
                message="Usage: /sessions [show|export|grep|stats|doctor|rename|delete]",
            )
        infos = SessionStore.list_sessions(self.config.project_paths.sessions)
        if not infos:
            return SlashCommandResult(handled=True, message="No sessions.")
        lines = ["Sessions:"]
        for info in infos:
            last = f" last={info.last_role}/{info.last_type}" if info.last_role else ""
            model = f" model={info.provider}/{info.model}" if info.provider or info.model else ""
            env = f" env={info.environment}" if info.environment else ""
            stopped = f" stopped={info.stopped_reason}" if info.stopped_reason else ""
            cwd = f" cwd={info.cwd}" if info.cwd else ""
            lines.append(
                f"- {info.session_id} events={info.events} cost=${info.cost:.4f}"
                f"{model}{env}{stopped}{last}{cwd} path={info.path}"
            )
        return SlashCommandResult(handled=True, message="\n".join(lines))

    def _sessions_show(self, args: list[str]) -> SlashCommandResult:
        store = self._resolve_session_for_slash(args[0] if args else "latest")
        if isinstance(store, SlashCommandResult):
            return store
        limit = self._sessions_option_int(args[1:], "limit")
        events = store.load()
        if limit is not None:
            events = events[-max(limit, 0) :]
        metadata = store.load_metadata()
        lines = [
            f"Session {store.session_id}",
            f"events={len(events)} stored_events={metadata.events} turns={metadata.turns} cost=${metadata.cost:.4f}",
            f"model={'/'.join(part for part in [metadata.provider, metadata.model] if part)} env={metadata.environment or '-'} cwd={metadata.cwd or '-'}",
        ]
        for index, event in enumerate(events, start=1):
            lines.append(f"{index}. {event.role}/{event.type} {self._event_excerpt(event)}")
        return SlashCommandResult(handled=True, message="\n".join(lines))

    def _sessions_export(self, args: list[str]) -> SlashCommandResult:
        store = self._resolve_session_for_slash(args[0] if args else "latest")
        if isinstance(store, SlashCommandResult):
            return store
        output_format = self._sessions_option(args[1:], "format") or "jsonl"
        output = self._sessions_option(args[1:], "output")
        events = store.load()
        metadata = store.load_metadata()
        if output_format == "jsonl":
            rendered = "".join(event.model_dump_json() + "\n" for event in events)
        elif output_format == "json":
            rendered = json.dumps(
                {
                    "session_id": store.session_id,
                    "path": str(store.path),
                    "metadata": asdict(metadata),
                    "events": [event.model_dump(mode="json") for event in events],
                },
                ensure_ascii=False,
                indent=2,
            )
        elif output_format == "markdown":
            rendered = self._render_session_markdown(store, events)
        else:
            return SlashCommandResult(handled=True, message="Usage: /sessions export [SESSION] [format=jsonl|json|markdown] [output=PATH]")
        if output:
            path = Path(output)
            if not path.is_absolute():
                path = self.config.project_paths.root / path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(rendered, encoding="utf-8")
            return SlashCommandResult(handled=True, message=f"Exported session {store.session_id} to {path}")
        return SlashCommandResult(handled=True, message=rendered)

    def _sessions_grep(self, args: list[str]) -> SlashCommandResult:
        if not args:
            return SlashCommandResult(handled=True, message="Usage: /sessions grep QUERY [role=ROLE] [type=TYPE] [limit=N]")
        query = args[0].casefold()
        role = self._sessions_option(args[1:], "role")
        event_type = self._sessions_option(args[1:], "type")
        limit = self._sessions_option_int(args[1:], "limit") or 50
        matches: list[str] = []
        for info in SessionStore.list_sessions(self.config.project_paths.sessions):
            store = SessionStore(self.config.project_paths.sessions, session_id=info.session_id)
            for index, event in enumerate(store.load(), start=1):
                if role and event.role != role:
                    continue
                if event_type and event.type != event_type:
                    continue
                if query not in self._event_search_text(event).casefold():
                    continue
                matches.append(f"{info.session_id} #{index} {event.role}/{event.type} {self._event_excerpt(event)}")
                if len(matches) >= limit:
                    return SlashCommandResult(handled=True, message="\n".join(matches))
        return SlashCommandResult(handled=True, message="\n".join(matches) if matches else "No matching session events.")

    def _sessions_stats(self, args: list[str]) -> SlashCommandResult:
        store = self._resolve_session_for_slash(args[0] if args else "latest")
        if isinstance(store, SlashCommandResult):
            return store
        events = store.load()
        metadata = store.load_metadata()
        roles = Counter(event.role for event in events)
        types = Counter(event.type for event in events)
        return SlashCommandResult(
            handled=True,
            message=(
                f"Session {store.session_id}\n"
                f"path={store.path}\n"
                f"events={len(events)} metadata_events={metadata.events} turns={metadata.turns} cost=${metadata.cost:.4f}\n"
                f"provider={metadata.provider} model={metadata.model} env={metadata.environment} cwd={metadata.cwd}\n"
                f"roles={dict(sorted(roles.items()))}\n"
                f"types={dict(sorted(types.items()))}"
            ),
        )

    def _sessions_doctor(self, args: list[str]) -> SlashCommandResult:
        query_args = [arg for arg in args if not arg.startswith("--")]
        store = self._resolve_session_for_slash(query_args[0] if query_args else "latest")
        if isinstance(store, SlashCommandResult):
            return store
        events = store.repair() if "--repair" in args else store.load()
        issues = SessionStore.audit_protocol(events)
        if not issues:
            return SlashCommandResult(
                handled=True,
                message=f"ok session {store.session_id}: no tool protocol issues",
            )
        lines = [f"failed session {store.session_id}: {len(issues)} tool protocol issue(s)"]
        lines.extend(
            f"- #{issue.get('index')} {issue.get('type')} {issue.get('tool_name') or issue.get('tool_call_id')}: {issue.get('reason')}"
            for issue in issues
        )
        return SlashCommandResult(handled=True, message="\n".join(lines))

    def _sessions_rename(self, args: list[str]) -> SlashCommandResult:
        if len(args) < 2:
            return SlashCommandResult(handled=True, message="Usage: /sessions rename SESSION NEW_ID")
        store = self._resolve_session_for_slash(args[0])
        if isinstance(store, SlashCommandResult):
            return store
        new_id = self._safe_session_id(args[1])
        target = SessionStore(self.config.project_paths.sessions, session_id=new_id)
        if target.path.exists() or target.metadata_path.exists():
            return SlashCommandResult(handled=True, message=f"Target session already exists: {new_id}")
        store.path.rename(target.path)
        if store.metadata_path.exists():
            store.metadata_path.rename(target.metadata_path)
        target.update_metadata()
        return SlashCommandResult(handled=True, message=f"Renamed session {store.session_id} -> {target.session_id}")

    def _sessions_delete(self, args: list[str]) -> SlashCommandResult:
        if not args:
            return SlashCommandResult(handled=True, message="Usage: /sessions delete SESSION --yes")
        if "--yes" not in args and "-y" not in args:
            return SlashCommandResult(handled=True, message="Refusing to delete without --yes")
        store = self._resolve_session_for_slash(args[0])
        if isinstance(store, SlashCommandResult):
            return store
        if store.path.exists():
            store.path.unlink()
        if store.metadata_path.exists():
            store.metadata_path.unlink()
        return SlashCommandResult(handled=True, message=f"Deleted session {store.session_id}")

    def _resolve_session_for_slash(self, query: str) -> SessionStore | SlashCommandResult:
        try:
            return SessionStore.resolve(self.config.project_paths.sessions, query)
        except SessionNotFoundError:
            return SlashCommandResult(handled=True, message=f"Session not found: {query}")
        except SessionAmbiguousError as exc:
            return SlashCommandResult(
                handled=True,
                message=f"Session prefix is ambiguous: {exc.query}\nMatches: {', '.join(exc.matches)}",
            )

    @staticmethod
    def _sessions_option(args: list[str], name: str) -> str | None:
        prefix = f"{name}="
        for arg in args:
            if arg.startswith(prefix):
                return arg.split("=", 1)[1]
        return None

    @classmethod
    def _sessions_option_int(cls, args: list[str], name: str) -> int | None:
        raw = cls._sessions_option(args, name)
        if raw is None:
            return None
        try:
            return int(raw)
        except ValueError:
            return None

    @staticmethod
    def _safe_session_id(value: str) -> str:
        safe = "".join(char if char.isalnum() or char in {"-", "_"} else "-" for char in value).strip("-_")
        return safe or "session"

    @classmethod
    def _event_excerpt(cls, event, max_chars: int = 180) -> str:
        text = cls._event_search_text(event).replace("\r", " ").replace("\n", " ")
        text = " ".join(text.split())
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 3] + "..."

    @staticmethod
    def _event_search_text(event) -> str:
        parts = [event.role, event.type, str(event.content)]
        if event.extra:
            parts.append(json.dumps(event.extra, ensure_ascii=False, sort_keys=True))
        return " ".join(parts)

    @staticmethod
    def _render_session_markdown(store: SessionStore, events) -> str:
        lines = [f"# Session {store.session_id}", "", f"- Path: `{store.path}`", f"- Events: {len(events)}", ""]
        for index, event in enumerate(events, start=1):
            lines.extend(
                [
                    f"## {index}. {event.role}/{event.type}",
                    "",
                    "```text",
                    str(event.content),
                    "```",
                    "",
                ]
            )
            if event.extra:
                lines.extend(["```json", json.dumps(event.extra, ensure_ascii=False, indent=2), "```", ""])
        return "\n".join(lines)

    def _resume(self, args: list[str]) -> SlashCommandResult:
        query = args[0] if args else "latest"
        try:
            store = SessionStore.resolve(self.config.project_paths.sessions, query)
        except SessionNotFoundError:
            return SlashCommandResult(handled=True, message=f"Session not found: {query}")
        except SessionAmbiguousError as exc:
            return SlashCommandResult(
                handled=True,
                message=f"Session prefix is ambiguous: {exc.query}\nMatches: {', '.join(exc.matches)}",
            )
        runtime = AgentRuntime(
            cwd=self.config.project_paths.root,
            model=self.model_factory(self.config),
            config=self.config,
            session_store=store,
            permission_prompt=self.permission_prompt,
        )
        self.runtime = runtime
        return SlashCommandResult(
            handled=True,
            message=f"Resumed session {store.session_id} with {len(runtime.messages)} events.",
            runtime=runtime,
        )

    def _rewind(self, args: list[str]) -> SlashCommandResult:
        if args:
            try:
                removed = self.runtime.rewind_events(int(args[0]))
            except ValueError:
                return SlashCommandResult(handled=True, message="Usage: /rewind [event_count]")
        else:
            removed = self.runtime.rewind_last_turn()
        return SlashCommandResult(handled=True, message=f"Rewound {removed} events.")

    def _compact(self, args: list[str]) -> SlashCommandResult:
        boundary = self.runtime.compact()
        return SlashCommandResult(
            handled=True,
            message=(
                "Compacted current session. "
                f"events={boundary.extra.get('original_events')} -> {boundary.extra.get('remaining_events')}"
            ),
        )

    def _model(self, args: list[str]) -> SlashCommandResult:
        providers = self.config.load_providers()
        if args:
            name = args[0]
            if name not in providers.providers:
                return SlashCommandResult(handled=True, message=f"Unknown provider: {name}")
            providers.active = name
            self.config.save_providers(providers)
            self.runtime.model = self.model_factory(self.config)
            provider = providers.providers[name]
            self.runtime.session_store.update_metadata(provider=name, model=provider.model)
            return SlashCommandResult(handled=True, message=f"Active provider: {name} -> {provider.model}")
        active = self.config.active_provider()
        if active is None:
            return SlashCommandResult(handled=True, message="No provider configured.")
        lines = [self._render_provider("Active provider", active)]
        if providers.providers:
            lines.append("Providers:")
            for name, provider in providers.providers.items():
                marker = "*" if name == providers.active else "-"
                lines.append(f"{marker} {self._render_provider(name, provider)}")
        return SlashCommandResult(handled=True, message="\n".join(lines))

    @staticmethod
    def _render_provider(label: str, provider) -> str:
        caps = []
        if provider.supports_tool_calls:
            caps.append("tools")
        if provider.supports_thinking:
            caps.append("thinking")
        if provider.supports_json_mode:
            caps.append("json")
        if provider.context_window:
            caps.append(f"context={provider.context_window}")
        if provider.max_output_tokens:
            caps.append(f"max_output={provider.max_output_tokens}")
        cost = ""
        if provider.input_cost_per_million is not None or provider.output_cost_per_million is not None:
            cost = f" cost(in/out per 1M)={provider.input_cost_per_million or 0:g}/{provider.output_cost_per_million or 0:g}"
        return f"{label}: {provider.model} [{', '.join(caps) or 'no declared capabilities'}]{cost}"

    def _permissions(self, args: list[str]) -> SlashCommandResult:
        settings = self.config.load_project_settings()
        if args:
            if args[0] == "add-dir":
                if len(args) < 2:
                    return SlashCommandResult(handled=True, message="Usage: /permissions add-dir PATH")
                path = self._resolve_workspace_dir(" ".join(args[1:]))
                if path not in settings.workspace_dirs:
                    settings.workspace_dirs.append(path)
                self.config.save_project_settings(settings)
                self.runtime.update_settings(settings)
                return SlashCommandResult(handled=True, message=f"Added workspace dir: {path}")
            if args[0] == "remove-dir":
                if len(args) < 2:
                    return SlashCommandResult(handled=True, message="Usage: /permissions remove-dir PATH")
                path = self._resolve_workspace_dir(" ".join(args[1:]))
                settings.workspace_dirs = [item for item in settings.workspace_dirs if item != path]
                self.config.save_project_settings(settings)
                self.runtime.update_settings(settings)
                return SlashCommandResult(handled=True, message=f"Removed workspace dir: {path}")
            if args[0] == "clear-rules":
                settings.permission_rules = []
                self.config.save_project_settings(settings)
                self.runtime.update_settings(settings)
                return SlashCommandResult(handled=True, message="Cleared permission rules.")
            if args[0] in {"allow", "ask", "deny"}:
                if len(args) < 2:
                    return SlashCommandResult(
                        handled=True,
                        message="Usage: /permissions allow|ask|deny TOOL [summary=PATTERN|path=PATTERN|command=PATTERN]",
                    )
                rule = self._parse_permission_rule(args)
                settings.permission_rules.append(rule)
                self.config.save_project_settings(settings)
                self.runtime.update_settings(settings)
                return SlashCommandResult(handled=True, message=f"Added permission rule: {rule.model_dump()}")
            mode = args[0]
            allowed = {"default", "ask-all", "plan", "yolo", "deny-writes"}
            if mode not in allowed:
                return SlashCommandResult(
                    handled=True,
                    message=f"Unknown permission mode: {mode}\nAllowed: {', '.join(sorted(allowed))}",
                )
            if mode == "plan" and settings.permission_mode != "plan":
                settings.plan_return_permission_mode = settings.permission_mode
            elif mode != "plan":
                settings.plan_return_permission_mode = None
            settings.permission_mode = mode
            self.config.save_project_settings(settings)
            self.runtime.update_settings(settings)
            return SlashCommandResult(handled=True, message=f"Permission mode: {mode}")
        self.runtime.permissions = PermissionManager(settings, project_root=self.config.project_paths.root)
        return SlashCommandResult(
            handled=True,
            message=self._render_permissions(settings),
        )

    @staticmethod
    def _parse_permission_rule(args: list[str]) -> PermissionRule:
        decision = args[0]
        tool = args[1]
        values = {"summary": None, "path": None, "command": None}
        for item in args[2:]:
            key, sep, value = item.partition("=")
            if sep and key in values:
                values[key] = value
            elif values["summary"] is None:
                values["summary"] = item
        return PermissionRule(
            decision=decision,  # type: ignore[arg-type]
            tool=tool,
            summary=values["summary"],
            path=values["path"],
            command=values["command"],
            reason="slash command permission rule",
        )

    @staticmethod
    def _render_permissions(settings) -> str:
        lines = [
            f"Permission mode: {settings.permission_mode}",
            f"plan_return_permission_mode={settings.plan_return_permission_mode or ''}",
            f"always_allow={settings.always_allow}",
            f"always_ask={settings.always_ask}",
            f"always_deny={settings.always_deny}",
            "workspace_dirs:",
        ]
        if settings.workspace_dirs:
            lines.extend(f"- {path}" for path in settings.workspace_dirs)
        else:
            lines.append("- <project only>")
        lines.append("permission_rules:")
        if settings.permission_rules:
            lines.extend(f"- {rule.model_dump()}" for rule in settings.permission_rules)
        else:
            lines.append("- none")
        return "\n".join(lines)

    def _mcp(self, args: list[str]) -> SlashCommandResult:
        server_lines = []
        for path in [self.config.global_paths.mcp, self.config.project_paths.mcp]:
            data = read_yaml(path, {"servers": {}})
            for name, cfg in data.get("servers", {}).items():
                server_lines.append(f"- {name}: {cfg.get('command', '<missing command>')} ({path})")
        tool_names = [tool.name for tool in self.runtime.registry.all() if tool.name.startswith("mcp__")]
        if not server_lines and not tool_names:
            return SlashCommandResult(handled=True, message="No MCP servers or tools configured.")
        lines = ["MCP servers:", *(server_lines or ["- none"])]
        lines.append("MCP tools:")
        lines.extend(f"- {name}" for name in tool_names) if tool_names else lines.append("- none")
        errors = getattr(self.runtime.mcp_loader, "errors", [])
        if errors:
            lines.append("MCP errors:")
            lines.extend(f"- {error}" for error in errors)
        return SlashCommandResult(handled=True, message="\n".join(lines))

    def _skills(self, args: list[str]) -> SlashCommandResult:
        skills = SkillLoader(self.config.project_paths, self.config.global_paths).load()
        if not skills:
            return SlashCommandResult(handled=True, message="No skills found.")
        lines = []
        for skill in skills:
            description = f" - {skill.description}" if skill.description else ""
            triggers = f" triggers={list(skill.triggers)}" if skill.triggers else ""
            lines.append(f"- {skill.name}: {skill.path}{description}{triggers}")
        return SlashCommandResult(
            handled=True,
            message="\n".join(lines),
        )

    def _plugins(self, args: list[str]) -> SlashCommandResult:
        plugins = PluginLoader(self.config.project_paths, self.config.global_paths).load()
        if not plugins:
            return SlashCommandResult(handled=True, message="No plugins found.")
        lines: list[str] = []
        for plugin in plugins:
            commands = ", ".join(f"/{name}" for name in plugin.command_specs()) or "no commands"
            lines.append(f"- {plugin.name}: {plugin.root} ({commands})")
        return SlashCommandResult(handled=True, message="\n".join(lines))

    def _agents(self, args: list[str]) -> SlashCommandResult:
        definitions = AgentDefinitionLoader(self.config.project_paths.agents).load()
        if not definitions:
            return SlashCommandResult(handled=True, message="No project agents found.")
        lines = []
        for definition in definitions:
            tools = f" tools={list(definition.tools)}" if definition.tools else ""
            model = f" model={definition.model}" if definition.model else ""
            description = f" - {definition.description}" if definition.description else ""
            lines.append(f"- {definition.name}: {definition.path}{tools}{model}{description}")
        return SlashCommandResult(handled=True, message="\n".join(lines))

    def _tasks(self, args: list[str]) -> SlashCommandResult:
        if len(args) >= 2 and args[0] == "show":
            return SlashCommandResult(handled=True, message=self.runtime.task_manager.read_summary(args[1]))
        if len(args) >= 2 and args[0] == "output":
            return SlashCommandResult(
                handled=True,
                message=self.runtime.task_manager.read_output(args[1], summary="--summary" in args[2:]),
            )
        if len(args) >= 2 and args[0] == "summary":
            return SlashCommandResult(handled=True, message=self.runtime.task_manager.read_summary(args[1]))
        if len(args) >= 2 and args[0] == "cancel":
            if self.runtime.task_manager.cancel(args[1]):
                return SlashCommandResult(handled=True, message=f"Cancellation requested for {args[1]}.")
            return SlashCommandResult(handled=True, message=f"Task cannot be cancelled or was not found: {args[1]}")
        if len(args) >= 2 and args[0] == "resume":
            foreground = "--foreground" in args[2:]
            return SlashCommandResult(
                handled=True,
                message=self.runtime.resume_subagent_task(args[1], background=not foreground),
            )
        if args:
            return SlashCommandResult(
                handled=True,
                message="Usage: /tasks [show TASK_ID|output TASK_ID [--summary]|summary TASK_ID|cancel TASK_ID|resume TASK_ID [--foreground]]",
            )
        return SlashCommandResult(handled=True, message=self.runtime.task_manager.render_tasks())

    def _todos(self, args: list[str]) -> SlashCommandResult:
        store = TodoStore(self.config.project_paths.tasks)
        if args and args[0] == "clear":
            store.clear()
            return SlashCommandResult(handled=True, message=f"Cleared todos at {store.path}.")
        if args:
            return SlashCommandResult(handled=True, message="Usage: /todos [clear]")
        return SlashCommandResult(handled=True, message=store.render())

    def _memory(self, args: list[str]) -> SlashCommandResult:
        store = MemoryStore(self.config.project_paths.memory)
        if args and args[0] in {"read", "show"} and len(args) >= 2:
            entry = store.read(args[1])
            if entry is None:
                return SlashCommandResult(handled=True, message=f"Memory not found: {args[1]}")
            return SlashCommandResult(
                handled=True,
                message=(
                    f"# {entry.name}\n"
                    f"type={entry.memory_type} tags={list(entry.tags)} paths={list(entry.paths)}\n"
                    f"updated_at={entry.updated_at or '-'} path={entry.path}\n\n"
                    f"{entry.body}"
                ),
            )
        if args and args[0] == "search" and len(args) >= 2:
            matches = store.search(" ".join(args[1:]), limit=12)
            if not matches:
                return SlashCommandResult(handled=True, message="No matching memories.")
            return SlashCommandResult(
                handled=True,
                message="\n".join(
                    f"- {entry.name} score={entry.score:.2f} type={entry.memory_type} tags={list(entry.tags)} path={entry.path}"
                    for entry in matches
                ),
            )
        if args and args[0] == "write" and len(args) >= 3:
            memory_type = "project"
            name = args[1]
            body_args = args[2:]
            if name in {"user", "feedback", "project", "reference"} and len(args) >= 4:
                memory_type = name
                name = args[2]
                body_args = args[3:]
            elif body_args and body_args[0].startswith("type="):
                memory_type = body_args[0].split("=", 1)[1]
                body_args = body_args[1:]
            entry = store.write(name, " ".join(body_args), memory_type=memory_type)
            return SlashCommandResult(handled=True, message=f"Wrote memory: {entry.path}")
        if args and args[0] in {"delete", "forget"} and len(args) >= 2:
            if args[0] == "forget":
                removed = store.forget(" ".join(args[1:]), limit=8)
                if removed:
                    return SlashCommandResult(
                        handled=True,
                        message="Forgot memories:\n" + "\n".join(f"- {entry.name}: {entry.path}" for entry in removed),
                    )
                return SlashCommandResult(handled=True, message="No matching memories to forget.")
            if store.delete(args[1]):
                return SlashCommandResult(handled=True, message=f"Deleted memory: {args[1]}")
            return SlashCommandResult(handled=True, message=f"Memory not found: {args[1]}")
        if args and args[0] == "doctor":
            return SlashCommandResult(handled=True, message=store.doctor())
        if args and args[0] == "list":
            args = []
        if args:
            return SlashCommandResult(
                handled=True,
                message="Usage: /memory [list|show NAME|search QUERY|write [TYPE] NAME TEXT|delete NAME|forget QUERY|doctor]",
            )
        entries = store.list()
        if not entries:
            return SlashCommandResult(handled=True, message="No project memory files found.")
        return SlashCommandResult(
            handled=True,
            message="\n".join(
                f"- {entry.name} type={entry.memory_type} tags={list(entry.tags)} updated_at={entry.updated_at or '-'} path={entry.path}"
                for entry in entries
            ),
        )

    def _quick_memory(self, text: str) -> SlashCommandResult:
        body = text.lstrip("#").strip()
        if not body:
            return SlashCommandResult(handled=True, message="Usage: # memory text")
        name = body[:48].strip() or "quick-note"
        entry = MemoryStore(self.config.project_paths.memory).write(name, body, memory_type="user")
        return SlashCommandResult(handled=True, message=f"Wrote memory: {entry.path}")

    def _doctor(self, args: list[str]) -> SlashCommandResult:
        provider = self.config.active_provider()
        active = provider.name + " -> " + provider.model if provider else "none"
        settings = self.config.load_project_settings()
        cache_lines = [
            f"{name}={os.environ.get(name, '')}"
            for name in ["PYCC_AGENT_HOME", "PIP_CACHE_DIR", "RUFF_CACHE_DIR", "PYTEST_CACHE_DIR", "TMP", "TEMP"]
        ]
        return SlashCommandResult(
            handled=True,
            message=(
                f"Project: {self.config.project_paths.root}\n"
                f"Project state: {self.config.project_paths.state}\n"
                f"Global config: {self.config.global_paths.root}\n"
                f"Environment: {EnvironmentFactory.describe(settings)}\n"
                f"Active provider: {active}\n"
                f"Workspace dirs: {settings.workspace_dirs or ['<project only>']}\n"
                f"Session: {self.runtime.session_store.session_id}\n"
                + "\n".join(cache_lines)
            ),
        )

    def _init(self, args: list[str]) -> SlashCommandResult:
        path = self.config.project_paths.root / "PYCC.md"
        if path.exists():
            return SlashCommandResult(handled=True, message=f"Already exists: {path}")
        path.write_text(
            "# Project Instructions\n\n"
            "- Describe the project architecture, test commands, coding conventions, and safety notes here.\n"
            "- py-cc-agent loads this file into context automatically.\n"
            "- You can include another text file with `@relative/path.md` on its own line.\n",
            encoding="utf-8",
        )
        return SlashCommandResult(handled=True, message=f"Created {path}")

    def _environment(self, args: list[str]) -> SlashCommandResult:
        settings = self.config.load_project_settings()
        if args:
            name = args[0]
            if name != "local" and name not in settings.environments:
                return SlashCommandResult(handled=True, message=f"Unknown environment: {name}")
            settings.default_environment = name
            self.config.save_project_settings(settings)
            self.runtime.update_settings(settings)
            self.runtime.environment = EnvironmentFactory.create(settings, project_root=self.config.project_paths.root)
            self.runtime.session_store.update_metadata(environment=self.runtime.environment.name)
            return SlashCommandResult(handled=True, message=f"Environment: {EnvironmentFactory.describe(settings)}")
        lines = [f"Active environment: {EnvironmentFactory.describe(settings)}"]
        if settings.environments:
            lines.append("Configured environments:")
            for name, spec in sorted(settings.environments.items()):
                lines.append(f"- {name}: {spec.type}")
        else:
            lines.append("Configured environments: local only")
        return SlashCommandResult(handled=True, message="\n".join(lines))

    def _plugin_command(self, command: str, args: list[str]) -> SlashCommandResult | None:
        for plugin, specs in self._plugin_command_specs():
            if command not in specs:
                continue
            spec = specs[command]
            raw_command = spec.get("command")
            if not raw_command:
                return SlashCommandResult(handled=True, message=f"Plugin command /{command} has no command.")
            if not isinstance(raw_command, (str, list)):
                return SlashCommandResult(
                    handled=True,
                    message=f"Plugin command /{command} command must be a string or list.",
                )
            payload = {
                "command": command,
                "args": args,
                "project_root": str(self.config.project_paths.root),
                "session_id": self.runtime.session_store.session_id,
                "plugin": plugin.name,
            }
            env = {
                **os.environ,
                "PYCC_PLUGIN_NAME": plugin.name,
                "PYCC_PLUGIN_ROOT": str(plugin.root),
                "PYCC_PROJECT_ROOT": str(self.config.project_paths.root),
                "PYCC_COMMAND_ARGS": json.dumps(args, ensure_ascii=False),
            }
            timeout = float(spec.get("timeout", 60))
            try:
                completed = subprocess.run(
                    raw_command if isinstance(raw_command, str) else [str(part) for part in raw_command],
                    cwd=plugin.root,
                    input=json.dumps(payload, ensure_ascii=False),
                    text=True,
                    capture_output=True,
                    timeout=timeout,
                    shell=isinstance(raw_command, str),
                    env=env,
                )
            except subprocess.TimeoutExpired:
                return SlashCommandResult(
                    handled=True,
                    message=f"Plugin command /{command} timed out after {timeout:g}s.",
                )
            except OSError as exc:
                return SlashCommandResult(
                    handled=True,
                    message=f"Plugin command /{command} failed: {type(exc).__name__}: {exc}",
                )
            stdout = completed.stdout.strip()
            stderr = completed.stderr.strip()
            message = stdout
            if stdout:
                try:
                    parsed = json.loads(stdout)
                    if isinstance(parsed, dict) and parsed.get("message"):
                        message = str(parsed["message"])
                except json.JSONDecodeError:
                    pass
            if completed.returncode != 0:
                message = f"Plugin command /{command} failed with exit {completed.returncode}."
                if stderr:
                    message += f"\n{stderr}"
            elif stderr:
                message = f"{message}\n{stderr}" if message else stderr
            return SlashCommandResult(handled=True, message=message or f"/{command} completed.")
        return None

    def _plugin_command_specs(self) -> list[tuple[Plugin, dict[str, dict[str, Any]]]]:
        return [
            (plugin, specs)
            for plugin in PluginLoader(self.config.project_paths, self.config.global_paths).load()
            if (specs := plugin.command_specs())
        ]

    def _help_text(self) -> str:
        lines = [
            "Slash commands:",
            "/help - show commands",
            "/model [provider] - show or switch model provider",
            "/permissions [mode|allow|ask|deny|clear-rules] - manage permission mode and rules",
            "/permissions add-dir|remove-dir PATH - manage workspace write allowlist",
            "/mcp - list MCP servers and tools",
            "/skills - list loaded skills",
            "/plugins - list loaded plugins",
            "/agents - list project agent definitions",
            "/tasks [show TASK_ID|output TASK_ID [--summary]|summary TASK_ID|cancel TASK_ID|resume TASK_ID] - manage background tasks",
            "/todos [clear] - show or clear the project todo list",
            "/memory [list|show|search|write|delete|forget|doctor] - manage project memory files",
            "/environment [name] - show or switch runtime environment",
            "/compact - compact current transcript",
            "/resume [session_id] - resume latest or selected session",
            "/rewind [event_count] - rewind last turn or N events",
            "/sessions [show|export|grep|stats|doctor|rename|delete] - inspect session transcripts",
            "/doctor - show runtime paths",
            "/init - create PYCC.md project instructions",
            "# text - save a quick user memory",
            "/clear - clear the terminal",
            "/exit - quit",
        ]
        plugin_commands = [name for _plugin, specs in self._plugin_command_specs() for name in specs]
        if plugin_commands:
            lines.append("Plugin commands:")
            lines.extend(f"/{name}" for name in sorted(plugin_commands))
        return "\n".join(lines)

    def _resolve_workspace_dir(self, value: str) -> str:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = self.config.project_paths.root / path
        return str(path.resolve())
