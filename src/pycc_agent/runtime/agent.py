from __future__ import annotations

import concurrent.futures
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pycc_agent.agents import AgentDefinitionLoader
from pycc_agent.config import ConfigManager, PermissionRule, ProjectSettings
from pycc_agent.context import ContextManager, compact_messages_text
from pycc_agent.environments import Environment, EnvironmentFactory, LocalEnvironment
from pycc_agent.events import ToolCall, TranscriptEvent
from pycc_agent.hooks import HookManager
from pycc_agent.mcp import McpLoader
from pycc_agent.models import ModelProvider, ModelProviderError
from pycc_agent.permissions import PermissionDecision, PermissionManager
from pycc_agent.runtime.transport import LocalSessionTransport, SessionTransport
from pycc_agent.sessions import SessionStore
from pycc_agent.tasks import TaskManager
from pycc_agent.tools import ToolContext, ToolRegistry, ToolResult

PermissionPromptResult = bool | str
PermissionPrompt = Callable[[ToolCall, str], PermissionPromptResult]


@dataclass
class RuntimeResult:
    session_id: str
    result: str
    turns: int
    cost: float
    stopped_reason: str


class AgentRuntime:
    def __init__(
        self,
        *,
        cwd: Path | str,
        model: ModelProvider,
        config: ConfigManager | None = None,
        registry: ToolRegistry | None = None,
        environment: Environment | None = None,
        session_store: SessionStore | None = None,
        settings: ProjectSettings | None = None,
        permission_prompt: PermissionPrompt | None = None,
        ask_user: Callable[[str], str] | None = None,
        hooks: HookManager | None = None,
        transport: SessionTransport | None = None,
    ):
        self.cwd = Path(cwd).resolve()
        self.config = config or ConfigManager.create(self.cwd)
        self.settings = settings or self.config.load_project_settings()
        self.model = model
        self.registry = registry or ToolRegistry.with_builtins()
        self.mcp_loader = McpLoader(self.config.project_paths, self.config.global_paths)
        self.mcp_loader.load_into(self.registry)
        self.environment = environment or EnvironmentFactory.create(self.settings, project_root=self.cwd)
        self.session_store = session_store or SessionStore(self.config.project_paths.sessions)
        self.transport = transport or LocalSessionTransport()
        self.permission_prompt = permission_prompt
        self.ask_user = ask_user
        self.session_permission_rules: list[PermissionRule] = []
        self.permissions = PermissionManager(
            self.settings,
            project_root=self.cwd,
            session_rules=self.session_permission_rules,
        )
        self.hooks = hooks or HookManager.with_plugins(self.config.project_paths, self.config.global_paths)
        self.task_manager = TaskManager(self.config.project_paths.tasks)
        self._background_executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)
        self._background_futures: dict[str, concurrent.futures.Future[str]] = {}
        self._compact_failures = 0
        self.messages = self.session_store.repair()
        self.cost = sum(float(e.extra.get("cost", 0.0)) for e in self.messages)
        self._initialize_session_metadata()

    def run(self, prompt: str) -> RuntimeResult:
        if not any(e.role == "system" for e in self.messages):
            self._append(
                TranscriptEvent(
                    role="system",
                    content=ContextManager(
                        self.config.project_paths,
                        self.config.global_paths,
                    ).build_system_prompt([tool.name for tool in self.registry.all()], user_prompt=prompt),
                )
            )
            self.hooks.emit("session_start", {"session_id": self.session_store.session_id, "cwd": str(self.cwd)})
        self._append(TranscriptEvent(role="user", content=prompt))

        turns = 0
        last_text = ""
        while True:
            if self.settings.max_turns and turns >= self.settings.max_turns:
                return self._result(last_text, turns, "max_turns")
            if self.settings.cost_limit and self.cost >= self.settings.cost_limit:
                return self._result(last_text, turns, "cost_limit")

            turns += 1
            self._emit_runtime_event("model_start", {"turn": turns, "model": self._model_name()})
            try:
                response = self._query_model(self.registry.schemas_for_model())
            except ModelProviderError as exc:
                self._emit_runtime_event(
                    "error",
                    {"turn": turns, "category": exc.category, "retryable": exc.retryable, "message": str(exc)},
                )
                self._append(
                    TranscriptEvent(
                        role="event",
                        type="model_error",
                        content=str(exc),
                        extra={"category": exc.category, "retryable": exc.retryable},
                    )
                )
                return self._result(str(exc), turns, "model_error")
            except KeyboardInterrupt:
                self._emit_runtime_event("cancelled", {"phase": "model", "turn": turns})
                self._append(
                    TranscriptEvent(
                        role="event",
                        type="model_cancelled",
                        content="Model generation interrupted by user.",
                    )
                )
                return self._result("Interrupted by user.", turns, "interrupted")
            self._emit_runtime_event(
                "model_stop",
                {
                    "turn": turns,
                    "tool_calls": [call.model_dump() for call in response.tool_calls],
                    "usage": response.usage,
                    "cost": response.cost,
                },
            )
            self.cost += response.cost
            last_text = response.content
            self._append(
                TranscriptEvent(
                    role="assistant",
                    content=response.content,
                    extra={
                        "tool_calls": [call.model_dump() for call in response.tool_calls],
                        "usage": response.usage,
                        "cost": response.cost,
                    },
                )
            )

            if not response.tool_calls:
                self.hooks.emit("stop", {"session_id": self.session_store.session_id, "turns": turns})
                return self._result(last_text, turns, "completed")

            results = self._execute_tool_calls(response.tool_calls)
            for call, result in results:
                self._append(
                    TranscriptEvent(
                        role="tool",
                        type="tool_result",
                        content=result.content,
                        extra={
                            "tool_call_id": call.id,
                            "tool_name": call.name,
                            "ok": result.ok,
                            "metadata": result.metadata,
                            "truncated": result.truncated,
                            "artifact_path": result.artifact_path,
                            "return_code": result.return_code,
                        },
                    )
                )

            if self._messages_size() > self.settings.auto_compact_chars:
                self.compact()

    def compact(self) -> TranscriptEvent:
        self._emit_runtime_event("compact_start", {"session_id": self.session_store.session_id})
        self.hooks.emit("pre_compact", {"session_id": self.session_store.session_id})
        original_messages = list(self.messages)
        original_events = len(original_messages)
        summary_strategy = "extractive"
        summary = ""
        if self._compact_failures < 3:
            try:
                summary = self._provider_compact_summary()
                summary_strategy = "provider"
                self._compact_failures = 0
            except Exception as exc:
                self._compact_failures += 1
                self._append(
                    TranscriptEvent(
                        role="event",
                        type="compact_error",
                        content=f"{type(exc).__name__}: {exc}",
                        extra={"compact_failures": self._compact_failures},
                    )
                )
        if not summary:
            summary = compact_messages_text([str(e.content) for e in self.messages if e.role != "system"])
        self.messages = [e for e in self.messages if e.role == "system"]
        recovery = TranscriptEvent(
            role="event",
            type="compact_recovery",
            content=ContextManager(
                self.config.project_paths,
                self.config.global_paths,
            ).build_compact_recovery_context(original_messages),
        )
        boundary = TranscriptEvent(
            role="event",
            type="compact_boundary",
            content=summary,
            extra={
                "original_events": original_events,
                "remaining_events": len(self.messages) + 2,
                "summary_strategy": summary_strategy,
                "compact_failures": self._compact_failures,
            },
        )
        self.messages.append(boundary)
        self.messages.append(recovery)
        self.session_store.replace(self.messages)
        self.transport.emit("transcript_event", boundary.model_dump())
        self.transport.emit("transcript_event", recovery.model_dump())
        self.hooks.emit("post_compact", {"session_id": self.session_store.session_id})
        self._emit_runtime_event("compact_finish", boundary.model_dump())
        return boundary

    def _provider_compact_summary(self) -> str:
        compactable = [event for event in self.messages if event.role != "system"]
        if len(compactable) < 2:
            return ""
        transcript = compact_messages_text(
            [
                f"{event.role}/{event.type}: {event.content}"
                for event in compactable
            ],
            max_chars=60_000,
        )
        prompt = (
            "Summarize this coding-agent transcript for session resume. Preserve:\n"
            "- user goals and decisions\n"
            "- files read or changed\n"
            "- commands run and results\n"
            "- permission decisions and denied actions\n"
            "- open tasks and next steps\n\n"
            f"{transcript}"
        )
        response = self.model.query(
            [
                TranscriptEvent(
                    role="system",
                    content="You are a precise transcript compactor. Return a compact but useful resume summary.",
                ),
                TranscriptEvent(role="user", content=prompt),
            ],
            [],
        )
        self.cost += response.cost
        text = response.content.strip()
        if not text:
            raise ValueError("Provider compaction returned an empty summary")
        return text

    def _query_model(self, tools: list[dict[str, Any]]) -> Any:
        stream = getattr(self.model, "stream", None)
        if not callable(stream):
            return self.model.query(self.messages, tools)
        final_response = None
        for event in stream(self.messages, tools):
            event_type = getattr(event, "type", "")
            if event_type == "delta" and getattr(event, "content", ""):
                self._emit_runtime_event("model_delta", {"content": event.content, "raw": event.raw})
            elif event_type == "stop":
                final_response = event.response
        if final_response is None:
            return self.model.query(self.messages, tools)
        return final_response

    def update_settings(self, settings: ProjectSettings) -> None:
        self.settings = settings
        self.permissions = PermissionManager(
            settings,
            project_root=self.cwd,
            session_rules=self.session_permission_rules,
        )
        self.session_store.update_metadata(permission_mode=settings.permission_mode)

    def rewind_last_turn(self) -> int:
        last_user_index = None
        for index in range(len(self.messages) - 1, -1, -1):
            if self.messages[index].role == "user":
                last_user_index = index
                break
        if last_user_index is None:
            return 0
        removed = len(self.messages) - last_user_index
        self.messages = self.messages[:last_user_index]
        self.session_store.replace(self.messages)
        self._append(
            TranscriptEvent(
                role="event",
                type="rewind",
                content=f"Rewound last user turn; removed {removed} events.",
            )
        )
        return removed

    def rewind_events(self, count: int) -> int:
        if count <= 0:
            return 0
        removable = max(0, len(self.messages) - 1) if any(e.role == "system" for e in self.messages) else len(self.messages)
        removed = min(count, removable)
        if removed == 0:
            return 0
        self.messages = self.messages[:-removed]
        self.session_store.replace(self.messages)
        self._append(
            TranscriptEvent(
                role="event",
                type="rewind",
                content=f"Rewound {removed} events.",
            )
        )
        return removed

    def spawn_subagent(self, input: dict) -> str:
        agent_type = str(input.get("agent_type") or "general")
        definition = AgentDefinitionLoader(self.config.project_paths.agents).find(agent_type)
        prompt = str(input.get("prompt", ""))
        if definition is not None and definition.prompt:
            prompt = f"{definition.prompt}\n\nTask:\n{prompt}"
        allowed_tools = [str(name) for name in input.get("allowed_tools") or []]
        if not allowed_tools and definition is not None:
            allowed_tools = list(definition.tools)
        task = self.task_manager.create(
            prompt,
            metadata={
                "agent_type": definition.name if definition is not None else agent_type,
                "agent_definition": str(definition.path) if definition is not None else "",
                "background": bool(input.get("background")),
                "allowed_tools": allowed_tools,
                "isolate_worktree": bool(input.get("isolate_worktree") or input.get("worktree")),
                "model": str(input.get("model") or (definition.model if definition is not None else "")),
                "max_turns": input.get("max_turns") or (definition.max_turns if definition is not None else None),
                "cost_limit": input.get("cost_limit") or (definition.cost_limit if definition is not None else None),
            },
        )
        if input.get("background"):
            future = self._background_executor.submit(self._run_subagent_task, task.task_id)
            self._background_futures[task.task_id] = future
            return f"{task.task_id} started in background. Use TaskList and TaskOutput to inspect progress."
        return self._run_subagent_task(task.task_id)

    def resume_subagent_task(self, task_id: str, *, background: bool = True) -> str:
        task = self.task_manager.get(task_id)
        if task is None:
            return f"Task not found: {task_id}"
        active = self._background_futures.get(task_id)
        if task.status == "running" and active is not None and not active.done():
            return f"{task_id} is already running."
        if task.status == "completed":
            return f"{task_id} is already completed and cannot be resumed."
        if not self.task_manager.resume(task_id):
            return f"Task cannot be resumed: {task_id}"
        if background:
            future = self._background_executor.submit(self._run_subagent_task, task_id)
            self._background_futures[task_id] = future
            return f"{task_id} resumed in background. Use TaskList and TaskOutput to inspect progress."
        return self._run_subagent_task(task_id)

    def _run_subagent_task(self, task_id: str) -> str:
        task = self.task_manager.get(task_id)
        if task is None:
            return f"Task not found: {task_id}"
        if self.task_manager.is_cancelled(task_id):
            return f"{task_id} was cancelled before start."
        self.task_manager.set_status(task_id, "running")
        self.task_manager.append_log(task_id, f"Task started: {task.prompt}")
        metadata = task.metadata or {}
        child_store = SessionStore(self.config.project_paths.sessions)
        child_store.update_metadata(
            task_id=task_id,
            parent_session_id=self.session_store.session_id,
            agent_type=str(metadata.get("agent_type") or "general"),
        )
        self.task_manager.set_status(task_id, "running", session_id=child_store.session_id)
        try:
            child_cwd, child_environment = self._prepare_subagent_workspace(task_id, metadata)
            child_registry = self._subagent_registry(metadata)
            child_settings = self._subagent_settings(metadata)
            child_model = self._subagent_model(metadata)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self.task_manager.append_log(task_id, error)
            self.task_manager.set_status(task_id, "failed", error=error)
            return f"{task_id} failed: {error}"
        child = AgentRuntime(
            cwd=child_cwd,
            model=child_model,
            config=self.config,
            registry=child_registry,
            environment=child_environment,
            session_store=child_store,
            settings=child_settings,
            permission_prompt=self.permission_prompt,
            hooks=self.hooks,
            transport=self.transport,
        )
        try:
            result = child.run(task.prompt)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self.task_manager.append_log(task_id, error)
            self.task_manager.set_status(task_id, "failed", error=error)
            return f"{task_id} failed: {error}"
        if self.task_manager.is_cancelled(task_id):
            self.task_manager.append_log(task_id, "Task finished after cancellation request.")
            return f"{task_id} cancelled."
        self.task_manager.append_log(task_id, result.result)
        self.task_manager.set_status(task_id, "completed", output=result.result)
        return f"{task_id} completed: {result.result}"

    def _subagent_registry(self, metadata: dict[str, Any]) -> ToolRegistry:
        allowed_tools = [str(name) for name in metadata.get("allowed_tools") or []]
        if not allowed_tools:
            return self.registry
        tools = []
        unknown = []
        for name in allowed_tools:
            try:
                tools.append(self.registry.get(name))
            except KeyError:
                unknown.append(name)
        if unknown:
            raise ValueError(f"Unknown sub-agent tools: {', '.join(unknown)}")
        return ToolRegistry(tools)

    def _subagent_settings(self, metadata: dict[str, Any]) -> ProjectSettings:
        settings = self.settings.model_copy(deep=True)
        if metadata.get("max_turns") is not None:
            settings.max_turns = max(1, int(metadata["max_turns"]))
        if metadata.get("cost_limit") is not None:
            settings.cost_limit = max(0.0, float(metadata["cost_limit"]))
        return settings

    def _subagent_model(self, metadata: dict[str, Any]) -> ModelProvider:
        requested = str(metadata.get("model") or "").strip()
        if not requested:
            return self.model
        config = getattr(self.model, "config", None)
        if config is None or not hasattr(config, "model_copy"):
            raise ValueError(
                f"Sub-agent requested model {requested!r}, but the active provider cannot be cloned with a different model."
            )
        model_name = self._normalize_subagent_model(requested, str(getattr(config, "model", "")))
        try:
            child_config = config.model_copy(deep=True, update={"model": model_name})
            return type(self.model)(child_config)
        except Exception as exc:
            raise ValueError(f"Failed to create sub-agent model {model_name!r}: {type(exc).__name__}: {exc}") from exc

    @staticmethod
    def _normalize_subagent_model(requested: str, parent_model: str) -> str:
        if "/" in requested or "/" not in parent_model:
            return requested
        provider_prefix = parent_model.split("/", 1)[0]
        return f"{provider_prefix}/{requested}"

    def _prepare_subagent_workspace(self, task_id: str, metadata: dict[str, Any]) -> tuple[Path, Environment]:
        if not metadata.get("isolate_worktree"):
            return self.cwd, self.environment
        if self.environment.name != "local":
            self.task_manager.append_log(task_id, "Worktree isolation is only available for local environments; sharing current environment.")
            return self.cwd, self.environment

        target = self.config.project_paths.worktrees / task_id
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            if self._git_worktree_add(target):
                self.task_manager.append_log(task_id, f"Created git worktree: {target}")
            else:
                shutil.copytree(
                    self.cwd,
                    target,
                    ignore=shutil.ignore_patterns(".git", ".py-cc-agent"),
                    dirs_exist_ok=True,
                )
                self.task_manager.append_log(task_id, f"Created copied workspace: {target}")

        record = self.task_manager.get(task_id)
        if record is not None:
            updated = record.metadata or {}
            updated["worktree_path"] = str(target)
            record.metadata = updated
            self.task_manager.save(record)
        env = LocalEnvironment(
            cwd=str(target),
            timeout=int(getattr(self.environment, "timeout", 60)),
            env=dict(getattr(self.environment, "env", {})),
        )
        return target, env

    def _git_worktree_add(self, target: Path) -> bool:
        try:
            inside = subprocess.run(
                ["git", "rev-parse", "--is-inside-work-tree"],
                cwd=self.cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=15,
            )
            if inside.returncode != 0 or inside.stdout.strip() != "true":
                return False
            result = subprocess.run(
                ["git", "worktree", "add", "--detach", str(target), "HEAD"],
                cwd=self.cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
            return result.returncode == 0
        except Exception:
            return False

    def _execute_tool_calls(self, calls: list[ToolCall]) -> list[tuple[ToolCall, ToolResult]]:
        output: list[tuple[ToolCall, ToolResult]] = []
        context = ToolContext(
            cwd=self.cwd,
            environment=self.environment,
            tool_results_dir=self.config.project_paths.tool_results,
            task_manager=self.task_manager,
            spawn_agent=self.spawn_subagent,
            resume_task=self.resume_subagent_task,
            ask_user=self.ask_user,
            session_id=self.session_store.session_id,
            task_id=self.session_store.load_metadata().task_id,
        )
        try:
            for readonly, batch in self._partition_tool_calls(calls):
                if readonly and len(batch) > 1:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(batch))) as pool:
                        futures = [pool.submit(self._run_one_tool, call, context) for call in batch]
                        output.extend(f.result() for f in futures)
                else:
                    for call in batch:
                        output.append(self._run_one_tool(call, context))
        except KeyboardInterrupt:
            self._emit_runtime_event("cancelled", {"phase": "tools"})
            completed = {call.id for call, _result in output}
            for call in calls:
                if call.id in completed:
                    continue
                result = ToolResult(ok=False, content="Tool cancelled by user.", metadata={"cancelled": True})
                self._emit_runtime_event("tool_result", {"tool_call": call.model_dump(), "result": result.model_dump()})
                output.append((call, result))
        return output

    def _partition_tool_calls(self, calls: list[ToolCall]) -> list[tuple[bool, list[ToolCall]]]:
        batches: list[tuple[bool, list[ToolCall]]] = []
        for call in calls:
            try:
                readonly = self.registry.get(call.name).is_readonly(call.input)
            except KeyError:
                readonly = False
            if readonly and batches and batches[-1][0]:
                batches[-1][1].append(call)
            else:
                batches.append((readonly, [call]))
        return batches

    def _run_one_tool(self, call: ToolCall, context: ToolContext) -> tuple[ToolCall, ToolResult]:
        self._emit_runtime_event("tool_start", {"tool_call": call.model_dump()})
        original_call_payload = call.model_dump()
        try:
            pre_payload = self.hooks.emit("pre_tool_use", {"tool_call": call.model_dump()})
        except KeyboardInterrupt:
            result = ToolResult(ok=False, content="Tool cancelled by user.", metadata={"cancelled": True})
            self._emit_tool_progress(call, "cancelled", phase="pre_tool_use")
            self._emit_runtime_event("tool_result", {"tool_call": call.model_dump(), "result": result.model_dump()})
            return call, result
        self._record_hook_feedback("pre_tool_use", pre_payload)
        if isinstance(pre_payload.get("tool_call"), dict):
            call = ToolCall(**pre_payload["tool_call"])
            if call.model_dump() != original_call_payload:
                self._emit_tool_progress(call, "tool_call_updated")
        self._emit_tool_progress(call, "pre_tool_use")
        try:
            self.registry.get(call.name)
        except KeyError:
            result = ToolResult(ok=False, content=f"Unknown tool: {call.name}")
            self._emit_tool_progress(call, "unknown_tool")
            self._emit_runtime_event("tool_result", {"tool_call": call.model_dump(), "result": result.model_dump()})
            return call, result
        self._emit_tool_progress(call, "resolved")
        try:
            self.registry.validate_call(call)
        except Exception as exc:
            result = ToolResult(ok=False, content=f"Tool input schema error: {type(exc).__name__}: {exc}")
            self._emit_tool_progress(call, "schema_error", error=f"{type(exc).__name__}: {exc}")
            self._emit_runtime_event("tool_result", {"tool_call": call.model_dump(), "result": result.model_dump()})
            return call, result
        self._emit_tool_progress(call, "schema_valid")
        decision = self.permissions.decide(call, self.registry)
        self._emit_tool_progress(call, "permission_decision", decision=decision.decision, reason=decision.reason)
        self._append(
            TranscriptEvent(
                role="event",
                type="permission_decision",
                content=decision.decision,
                extra={"tool_call": call.model_dump(), "reason": decision.reason},
            )
        )
        if decision.decision == "deny":
            result = ToolResult(ok=False, content=f"Permission denied: {decision.reason}")
            self._emit_tool_progress(call, "permission_denied", reason=decision.reason)
            self._emit_runtime_event("tool_result", {"tool_call": call.model_dump(), "result": result.model_dump()})
            return call, result
        if decision.decision == "ask":
            if self.permission_prompt is None:
                result = ToolResult(ok=False, content=f"Permission required: {decision.reason}")
                self._emit_tool_progress(call, "permission_required", reason=decision.reason)
                self._emit_runtime_event("tool_result", {"tool_call": call.model_dump(), "result": result.model_dump()})
                return call, result
            summary = self.registry.get(call.name).permission_summary(call.input)
            self._emit_tool_progress(call, "awaiting_permission", reason=decision.reason)
            self._emit_runtime_event(
                "permission_request",
                {"tool_call": call.model_dump(), "summary": summary, "reason": decision.reason},
            )
            try:
                prompt_result = self.permission_prompt(call, summary)
            except (EOFError, KeyboardInterrupt) as exc:
                result = ToolResult(
                    ok=False,
                    content=f"Permission prompt interrupted: {type(exc).__name__}",
                )
                self._emit_tool_progress(call, "permission_interrupted", error=type(exc).__name__)
                self._emit_runtime_event("tool_result", {"tool_call": call.model_dump(), "result": result.model_dump()})
                return call, result
            if self._prompt_result_remembers(prompt_result):
                remembered_decision = self._prompt_result_decision(prompt_result)
                if self._prompt_result_is_session_scoped(prompt_result):
                    self._remember_session_permission_decision(call, summary, remembered_decision)
                else:
                    self._remember_permission_decision(call, summary, remembered_decision)
            if not self._prompt_result_allows(prompt_result):
                result = ToolResult(ok=False, content="Permission rejected by user.")
                self._emit_tool_progress(call, "permission_rejected")
                self._emit_runtime_event("tool_result", {"tool_call": call.model_dump(), "result": result.model_dump()})
                return call, result
            self._emit_tool_progress(call, "permission_granted")

        try:
            self._emit_tool_progress(call, "running")
            result = self.registry.run(call, context)
        except KeyboardInterrupt:
            result = ToolResult(ok=False, content="Tool cancelled by user.", metadata={"cancelled": True})
            self._emit_tool_progress(call, "cancelled", phase="run")
        except Exception as exc:
            result = ToolResult(ok=False, content=f"{type(exc).__name__}: {exc}")
            self._emit_tool_progress(call, "exception", error=f"{type(exc).__name__}: {exc}")
        original_result_payload = result.model_dump()
        try:
            post_payload = self.hooks.emit("post_tool_use", {"tool_call": call.model_dump(), "result": result.model_dump()})
        except KeyboardInterrupt:
            post_payload = {}
            result = ToolResult(ok=False, content="Tool cancelled by user.", metadata={"cancelled": True})
            self._emit_tool_progress(call, "cancelled", phase="post_tool_use")
        self._record_hook_feedback("post_tool_use", post_payload)
        if isinstance(post_payload.get("result"), dict):
            result = ToolResult(**post_payload["result"])
            if result.model_dump() != original_result_payload:
                self._emit_tool_progress(call, "result_updated")
        self._emit_tool_progress(call, "post_tool_use", ok=result.ok)
        if call.name == "EnterPlanMode" and result.ok:
            self._enter_plan_mode(call)
        if call.name == "ExitPlanMode" and result.ok:
            self._approve_plan_mode(call)
        self._emit_runtime_event("tool_result", {"tool_call": call.model_dump(), "result": result.model_dump()})
        return call, result

    def _enter_plan_mode(self, call: ToolCall) -> None:
        if self.settings.permission_mode == "plan":
            return
        settings = self.settings.model_copy(deep=True)
        settings.plan_return_permission_mode = self.settings.permission_mode
        settings.permission_mode = "plan"
        self.config.save_project_settings(settings)
        self.update_settings(settings)
        self._append(
            TranscriptEvent(
                role="event",
                type="plan_started",
                content=str(call.input.get("reason", "")),
                extra={
                    "previous_permission_mode": settings.plan_return_permission_mode,
                    "permission_mode": "plan",
                    "tool_call_id": call.id,
                },
            )
        )

    def _approve_plan_mode(self, call: ToolCall) -> None:
        previous_mode = self.settings.permission_mode
        next_mode = self.settings.plan_return_permission_mode or "default"
        settings = self.settings.model_copy(deep=True)
        settings.permission_mode = next_mode
        settings.plan_return_permission_mode = None
        self.config.save_project_settings(settings)
        self.update_settings(settings)
        self._append(
            TranscriptEvent(
                role="event",
                type="plan_approved",
                content=str(call.input.get("plan", "")),
                extra={
                    "previous_permission_mode": previous_mode,
                    "permission_mode": next_mode,
                    "tool_call_id": call.id,
                },
            )
        )

    def _record_hook_feedback(self, event: str, payload: dict[str, Any]) -> None:
        feedback = {
            key: payload[key]
            for key in ["hook_errors", "hook_warnings", "hook_output"]
            if payload.get(key)
        }
        if not feedback:
            return
        lines = []
        for key in ["hook_errors", "hook_warnings", "hook_output"]:
            value = feedback.get(key)
            if isinstance(value, list):
                lines.extend(f"{key}: {item}" for item in value)
            elif value:
                lines.append(f"{key}: {value}")
        self._append(
            TranscriptEvent(
                role="event",
                type="hook_feedback",
                content="\n".join(lines),
                extra={
                    "hook_event": event,
                    "tool_call": payload.get("tool_call"),
                    **feedback,
                },
            )
        )

    def _append(self, event: TranscriptEvent) -> None:
        self.messages.append(event)
        self.session_store.append(event)
        self.transport.emit("transcript_event", event.model_dump())

    def _emit_runtime_event(self, event: str, payload: dict[str, Any]) -> None:
        self.transport.emit(event, payload)

    def _emit_tool_progress(self, call: ToolCall, stage: str, **extra: Any) -> None:
        self._emit_runtime_event(
            "tool_progress",
            {
                "tool_call": call.model_dump(),
                "stage": stage,
                **extra,
            },
        )

    def _model_name(self) -> str:
        return str(getattr(getattr(self.model, "config", None), "model", None) or getattr(self.model, "name", ""))

    def _initialize_session_metadata(self) -> None:
        active_provider = self.config.active_provider()
        model_name = getattr(getattr(self.model, "config", None), "model", None) or getattr(self.model, "name", "")
        provider_name = getattr(active_provider, "name", "") or getattr(self.model, "name", "")
        self.session_store.update_metadata(
            cwd=str(self.cwd),
            provider=provider_name,
            model=str(model_name),
            environment=self.environment.name,
            permission_mode=self.settings.permission_mode,
        )

    def _result(self, text: str, turns: int, stopped_reason: str) -> RuntimeResult:
        self.session_store.update_metadata(
            cost=self.cost,
            turns=turns,
            stopped_reason=stopped_reason,
        )
        return RuntimeResult(self.session_store.session_id, text, turns, self.cost, stopped_reason)

    def _messages_size(self) -> int:
        return sum(len(str(event.content)) for event in self.messages)

    @staticmethod
    def _prompt_result_allows(result: PermissionPromptResult) -> bool:
        if isinstance(result, bool):
            return result
        return result in {"allow", "allow_always", "always", "allow_session", "session"}

    @staticmethod
    def _prompt_result_remembers(result: PermissionPromptResult) -> bool:
        return isinstance(result, str) and result in {
            "allow_always",
            "deny_always",
            "always",
            "never",
            "allow_session",
            "deny_session",
            "session",
        }

    @staticmethod
    def _prompt_result_is_session_scoped(result: PermissionPromptResult) -> bool:
        return isinstance(result, str) and result in {"allow_session", "deny_session", "session"}

    @staticmethod
    def _prompt_result_decision(result: PermissionPromptResult) -> PermissionDecision:
        return "deny" if str(result) in {"deny_always", "never", "deny_session"} else "allow"

    def _remember_session_permission_decision(self, call: ToolCall, summary: str, decision: PermissionDecision) -> None:
        full_summary = f"{call.name}:{summary}"
        rule = PermissionManager.remember_rule(call, full_summary, decision).model_copy(
            update={
                "source": "session",
                "reason": f"session remembered {decision} decision",
            }
        )
        if rule not in self.session_permission_rules:
            self.session_permission_rules.append(rule)
            self._append(
                TranscriptEvent(
                    role="event",
                    type="permission_rule_added",
                    content=f"Session {decision} rule added for {call.name}.",
                    extra={"rule": rule.model_dump(mode="json"), "scope": "session"},
                )
            )

    def _remember_permission_decision(self, call: ToolCall, summary: str, decision: PermissionDecision) -> None:
        settings = self.config.load_project_settings()
        full_summary = f"{call.name}:{summary}"
        rule = PermissionManager.remember_rule(call, full_summary, decision)
        if rule not in settings.permission_rules:
            settings.permission_rules.append(rule)
            self.config.save_project_settings(settings)
            self.update_settings(settings)
