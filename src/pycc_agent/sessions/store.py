from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from pycc_agent.events import TranscriptEvent


@dataclass(frozen=True)
class SessionMetadata:
    session_id: str
    created_at: float = 0.0
    updated_at: float = 0.0
    cwd: str = ""
    provider: str = ""
    model: str = ""
    environment: str = ""
    permission_mode: str = ""
    task_id: str = ""
    parent_session_id: str = ""
    agent_type: str = ""
    turns: int = 0
    stopped_reason: str = ""
    events: int = 0
    last_role: str = ""
    last_type: str = ""
    last_content: str = ""
    cost: float = 0.0
    extra: dict[str, Any] | None = None


@dataclass(frozen=True)
class SessionInfo:
    session_id: str
    path: Path
    events: int
    metadata_path: Path | None = None
    updated_at: float = 0.0
    created_at: float = 0.0
    cwd: str = ""
    provider: str = ""
    model: str = ""
    environment: str = ""
    permission_mode: str = ""
    task_id: str = ""
    parent_session_id: str = ""
    agent_type: str = ""
    turns: int = 0
    stopped_reason: str = ""
    last_role: str = ""
    last_type: str = ""
    last_content: str = ""
    cost: float = 0.0


class SessionResolutionError(ValueError):
    pass


class SessionNotFoundError(SessionResolutionError):
    def __init__(self, query: str):
        self.query = query
        super().__init__(f"Session not found: {query}")


class SessionAmbiguousError(SessionResolutionError):
    def __init__(self, query: str, matches: list[str]):
        self.query = query
        self.matches = matches
        super().__init__(f"Session prefix is ambiguous: {query} ({', '.join(matches)})")


class SessionStore:
    def __init__(self, sessions_dir: Path, *, session_id: str | None = None):
        self.sessions_dir = sessions_dir
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id or uuid.uuid4().hex
        self.path = self.sessions_dir / f"{self.session_id}.jsonl"
        self.metadata_path = self.sessions_dir / f"{self.session_id}.meta.json"

    def append(self, event: TranscriptEvent) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(event.model_dump_json() + "\n")
        self._append_metadata(event)

    def replace(self, events: list[TranscriptEvent]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as handle:
            for event in events:
                handle.write(event.model_dump_json() + "\n")
        self._replace_metadata(events, stopped_reason="")

    def load_metadata(self) -> SessionMetadata:
        data: dict[str, Any] = {}
        if self.metadata_path.exists():
            try:
                loaded = json.loads(self.metadata_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                data = {}
        data.setdefault("session_id", self.session_id)
        return self._metadata_from_dict(data)

    def update_metadata(self, **fields: Any) -> SessionMetadata:
        data = asdict(self.load_metadata())
        data["extra"] = dict(data.get("extra") or {})
        now = time.time()
        data["created_at"] = data.get("created_at") or now
        data["updated_at"] = now
        for key, value in fields.items():
            if key in data:
                data[key] = value
            else:
                data["extra"][key] = value
        metadata = self._metadata_from_dict(data)
        self._write_metadata(metadata)
        return metadata

    def load(self) -> list[TranscriptEvent]:
        if not self.path.exists():
            return []
        events: list[TranscriptEvent] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                events.append(TranscriptEvent(**json.loads(line)))
            except Exception:
                events.append(
                    TranscriptEvent(
                        role="event",
                        type="corrupt_transcript_line",
                        content=line,
                    )
                )
        return events

    def repair(self) -> list[TranscriptEvent]:
        events = self.load()
        repaired: list[TranscriptEvent] = []
        pending: dict[str, dict[str, Any]] = {}
        changed = False

        def close_pending(reason: str) -> None:
            nonlocal changed
            for tool_call_id, call in list(pending.items()):
                repaired.append(
                    TranscriptEvent(
                        role="tool",
                        type="tool_result",
                        content=f"Tool call did not produce a result: {reason}",
                        extra={
                            "tool_call_id": tool_call_id,
                            "tool_name": str(call.get("name") or ""),
                            "ok": False,
                            "metadata": {"repair": True},
                            "truncated": False,
                            "artifact_path": None,
                            "return_code": None,
                        },
                    )
                )
                changed = True
            pending.clear()

        for event in events:
            if event.role in {"system", "user", "assistant"}:
                close_pending("next non-tool message arrived")
            if event.role == "tool":
                tool_call_id = str(event.extra.get("tool_call_id") or event.id)
                if tool_call_id not in pending:
                    repaired.append(
                        TranscriptEvent(
                            role="event",
                            type="orphan_tool_result",
                            content=event.content,
                            extra={
                                "original_event": event.model_dump(mode="json"),
                                "metadata": {"repair": True},
                            },
                        )
                    )
                    changed = True
                    continue
            repaired.append(event)
            if event.role == "assistant":
                for call in event.extra.get("tool_calls") or []:
                    if isinstance(call, dict) and call.get("id"):
                        pending[str(call["id"])] = call
            elif event.role == "tool":
                pending.pop(str(event.extra.get("tool_call_id") or event.id), None)
        close_pending("end of transcript")
        if changed:
            self.replace(repaired)
        return repaired

    def protocol_issues(self) -> list[dict[str, Any]]:
        return self.audit_protocol(self.load())

    @staticmethod
    def audit_protocol(events: list[TranscriptEvent]) -> list[dict[str, Any]]:
        issues: list[dict[str, Any]] = []
        pending: dict[str, dict[str, Any]] = {}

        def close_pending(index: int, reason: str) -> None:
            for tool_call_id, call in list(pending.items()):
                issues.append(
                    {
                        "type": "missing_tool_result",
                        "index": index,
                        "tool_call_id": tool_call_id,
                        "tool_name": str(call.get("name") or ""),
                        "reason": reason,
                    }
                )
            pending.clear()

        for index, event in enumerate(events, start=1):
            if event.role in {"system", "user", "assistant"}:
                close_pending(index, f"{event.role} message arrived before tool result")
            if event.role == "tool":
                tool_call_id = str(event.extra.get("tool_call_id") or event.id)
                if tool_call_id not in pending:
                    issues.append(
                        {
                            "type": "orphan_tool_result",
                            "index": index,
                            "tool_call_id": tool_call_id,
                            "tool_name": str(event.extra.get("tool_name") or ""),
                            "reason": "tool result has no pending assistant tool call",
                        }
                    )
                    continue
                pending.pop(tool_call_id, None)
                continue
            if event.role == "assistant":
                for position, call in enumerate(event.extra.get("tool_calls") or []):
                    if not isinstance(call, dict):
                        continue
                    tool_call_id = str(call.get("id") or "")
                    if not tool_call_id:
                        issues.append(
                            {
                                "type": "missing_tool_call_id",
                                "index": index,
                                "position": position,
                                "tool_name": str(call.get("name") or ""),
                                "reason": "assistant tool call has no id",
                            }
                        )
                        continue
                    pending[tool_call_id] = call
        close_pending(len(events) + 1, "end of transcript")
        return issues

    @classmethod
    def latest(cls, sessions_dir: Path) -> SessionStore | None:
        sessions_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(sessions_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not files:
            return None
        return cls(sessions_dir, session_id=files[0].stem)

    @classmethod
    def resolve(cls, sessions_dir: Path, query: str | None = None) -> SessionStore:
        sessions_dir.mkdir(parents=True, exist_ok=True)
        if query is None or query in {"", "latest"}:
            latest = cls.latest(sessions_dir)
            if latest is None:
                raise SessionNotFoundError(query or "latest")
            return latest

        exact = sessions_dir / f"{query}.jsonl"
        if exact.exists():
            return cls(sessions_dir, session_id=query)

        matches = sorted(
            (path.stem for path in sessions_dir.glob(f"{query}*.jsonl")),
            key=lambda session_id: (sessions_dir / f"{session_id}.jsonl").stat().st_mtime,
            reverse=True,
        )
        if not matches:
            raise SessionNotFoundError(query)
        if len(matches) > 1:
            raise SessionAmbiguousError(query, matches)
        return cls(sessions_dir, session_id=matches[0])

    @classmethod
    def list_sessions(cls, sessions_dir: Path) -> list[SessionInfo]:
        sessions_dir.mkdir(parents=True, exist_ok=True)
        infos: list[SessionInfo] = []
        for path in sorted(sessions_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
            store = cls(sessions_dir, session_id=path.stem)
            metadata = store.load_metadata()
            if metadata.events == 0 and path.exists():
                metadata = store._replace_metadata(store._load_valid_events(), preserve_runtime_fields=True)
            infos.append(
                SessionInfo(
                    session_id=path.stem,
                    path=path,
                    metadata_path=store.metadata_path if store.metadata_path.exists() else None,
                    events=metadata.events,
                    updated_at=metadata.updated_at or path.stat().st_mtime,
                    created_at=metadata.created_at,
                    cwd=metadata.cwd,
                    provider=metadata.provider,
                    model=metadata.model,
                    environment=metadata.environment,
                    permission_mode=metadata.permission_mode,
                    task_id=metadata.task_id,
                    parent_session_id=metadata.parent_session_id,
                    agent_type=metadata.agent_type,
                    turns=metadata.turns,
                    stopped_reason=metadata.stopped_reason,
                    last_role=metadata.last_role,
                    last_type=metadata.last_type,
                    last_content=metadata.last_content[:80],
                    cost=metadata.cost,
                )
            )
        return infos

    def _load_valid_events(self) -> list[TranscriptEvent]:
        if not self.path.exists():
            return []
        parsed = []
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                parsed.append(TranscriptEvent(**json.loads(line)))
            except Exception:
                continue
        return parsed

    def _append_metadata(self, event: TranscriptEvent) -> None:
        metadata = self.load_metadata()
        now = time.time()
        cost = metadata.cost + float(event.extra.get("cost", 0.0))
        updated = self._metadata_from_dict(
            {
                **asdict(metadata),
                "created_at": metadata.created_at or now,
                "updated_at": now,
                "events": metadata.events + 1,
                "last_role": event.role,
                "last_type": event.type,
                "last_content": str(event.content)[:400],
                "cost": cost,
            }
        )
        self._write_metadata(updated)

    def _replace_metadata(
        self,
        events: list[TranscriptEvent],
        *,
        preserve_runtime_fields: bool = False,
        stopped_reason: str | None = None,
    ) -> SessionMetadata:
        previous = self.load_metadata()
        now = time.time()
        last = events[-1] if events else None
        runtime_fields = asdict(previous) if preserve_runtime_fields else {}
        data = {
            **runtime_fields,
            "session_id": self.session_id,
            "created_at": previous.created_at or now,
            "updated_at": now,
            "events": len(events),
            "last_role": last.role if last else "",
            "last_type": last.type if last else "",
            "last_content": str(last.content)[:400] if last else "",
            "cost": sum(float(event.extra.get("cost", 0.0)) for event in events),
        }
        if stopped_reason is not None:
            data["stopped_reason"] = stopped_reason
        metadata = self._metadata_from_dict(data)
        self._write_metadata(metadata)
        return metadata

    def _write_metadata(self, metadata: SessionMetadata) -> None:
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(metadata)
        data["extra"] = data.get("extra") or {}
        self.metadata_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def _metadata_from_dict(data: dict[str, Any]) -> SessionMetadata:
        allowed = {field.name for field in fields(SessionMetadata)}
        normalized = {key: value for key, value in data.items() if key in allowed}
        normalized["session_id"] = str(normalized.get("session_id") or "")
        normalized["created_at"] = float(normalized.get("created_at") or 0.0)
        normalized["updated_at"] = float(normalized.get("updated_at") or 0.0)
        normalized["turns"] = int(normalized.get("turns") or 0)
        normalized["events"] = int(normalized.get("events") or 0)
        normalized["cost"] = float(normalized.get("cost") or 0.0)
        for key in [
            "cwd",
            "provider",
            "model",
            "environment",
            "permission_mode",
            "task_id",
            "parent_session_id",
            "agent_type",
            "stopped_reason",
            "last_role",
            "last_type",
            "last_content",
        ]:
            normalized[key] = str(normalized.get(key) or "")
        extra = normalized.get("extra")
        normalized["extra"] = extra if isinstance(extra, dict) else {}
        return SessionMetadata(**normalized)
