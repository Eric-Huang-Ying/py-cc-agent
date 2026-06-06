from __future__ import annotations

import json
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

TaskStatus = Literal["queued", "running", "completed", "failed", "cancelled"]


@dataclass
class TaskRecord:
    task_id: str
    prompt: str
    status: TaskStatus
    output: str = ""
    error: str = ""
    session_id: str = ""
    log_path: str = ""
    metadata: dict[str, Any] | None = None
    created_at: float = 0.0
    updated_at: float = 0.0

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "prompt": self.prompt,
            "status": self.status,
            "output": self.output,
            "error": self.error,
            "session_id": self.session_id,
            "log_path": self.log_path,
            "metadata": self.metadata or {},
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class TaskManager:
    def __init__(self, tasks_dir: Path):
        self.tasks_dir = tasks_dir
        self.tasks_dir.mkdir(parents=True, exist_ok=True)

    def create(self, prompt: str, *, metadata: dict[str, Any] | None = None) -> TaskRecord:
        now = time.time()
        task_id = f"task_{uuid.uuid4().hex[:10]}"
        record = TaskRecord(
            task_id=task_id,
            prompt=prompt,
            status="queued",
            log_path=str(self.tasks_dir / f"{task_id}.log"),
            metadata=metadata or {},
            created_at=now,
            updated_at=now,
        )
        self.save(record)
        return record

    def save(self, record: TaskRecord) -> None:
        record.updated_at = time.time()
        (self.tasks_dir / f"{record.task_id}.json").write_text(
            json.dumps(record.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def get(self, task_id: str) -> TaskRecord | None:
        path = self.tasks_dir / f"{task_id}.json"
        if not path.exists():
            return None
        return self._load(path)

    def list(self) -> list[TaskRecord]:
        records: list[TaskRecord] = []
        for path in sorted(self.tasks_dir.glob("task_*.json")):
            records.append(self._load(path))
        return records

    def set_status(
        self,
        task_id: str,
        status: TaskStatus,
        *,
        output: str | None = None,
        error: str | None = None,
        session_id: str | None = None,
    ) -> TaskRecord | None:
        record = self.get(task_id)
        if record is None:
            return None
        record.status = status
        if output is not None:
            record.output = output
            metadata = record.metadata or {}
            metadata["output_summary"] = self._summarize_text(output)
            record.metadata = metadata
        if error is not None:
            record.error = error
            metadata = record.metadata or {}
            metadata["error_summary"] = self._summarize_text(error)
            record.metadata = metadata
        if session_id is not None:
            record.session_id = session_id
        self.save(record)
        return record

    def append_log(self, task_id: str, text: str) -> None:
        record = self.get(task_id)
        if record is None:
            return
        log_path = Path(record.log_path or self.tasks_dir / f"{task_id}.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(text)
            if not text.endswith("\n"):
                handle.write("\n")

    def cancel(self, task_id: str) -> bool:
        record = self.get(task_id)
        if record is None:
            return False
        if record.status in {"completed", "failed", "cancelled"}:
            return False
        record.status = "cancelled"
        record.error = "Cancellation requested."
        self.save(record)
        self.append_log(task_id, "Cancellation requested.")
        return True

    def is_cancelled(self, task_id: str) -> bool:
        record = self.get(task_id)
        return record is not None and record.status == "cancelled"

    def resume(self, task_id: str) -> bool:
        record = self.get(task_id)
        if record is None or record.status == "completed":
            return False
        previous = record.status
        record.status = "queued"
        record.output = ""
        record.error = ""
        metadata = record.metadata or {}
        metadata["resumed_from_status"] = previous
        record.metadata = metadata
        self.save(record)
        self.append_log(task_id, f"Resume requested from {previous}.")
        return True

    def render_tasks(self) -> str:
        records = self.list()
        if not records:
            return "No tasks."
        counts = Counter(record.status for record in records)
        lines = [
            "Tasks: "
            f"total={len(records)} "
            + " ".join(f"{status}={counts.get(status, 0)}" for status in ["queued", "running", "completed", "failed", "cancelled"])
        ]
        for record in sorted(records, key=lambda item: item.updated_at, reverse=True):
            metadata = record.metadata or {}
            elapsed = max(record.updated_at - record.created_at, 0)
            summary = metadata.get("output_summary") or metadata.get("error_summary") or ""
            lines.append(
                f"- {record.task_id} [{record.status}] agent={metadata.get('agent_type') or '-'} "
                f"session={record.session_id or '-'} elapsed={elapsed:.1f}s"
            )
            lines.append(f"  prompt={self._one_line(record.prompt, 160)}")
            if summary:
                lines.append(f"  summary={self._one_line(str(summary), 180)}")
            if worktree := metadata.get("worktree_path"):
                lines.append(f"  worktree={worktree}")
            if last_log := self._last_log_line(record):
                lines.append(f"  last_log={self._one_line(last_log, 180)}")
            if record.log_path:
                lines.append(f"  log={record.log_path}")
        return "\n".join(lines)

    def read_output(self, task_id: str, *, summary: bool = False) -> str:
        if summary:
            return self.read_summary(task_id)
        record = self.get(task_id)
        if record is None:
            return f"Task not found: {task_id}"
        if record.output:
            return record.output
        if record.error:
            return record.error
        log = self.read_log(task_id)
        return log if log else ""

    def read_summary(self, task_id: str) -> str:
        record = self.get(task_id)
        if record is None:
            return f"Task not found: {task_id}"
        metadata = record.metadata or {}
        body = (
            metadata.get("output_summary")
            or metadata.get("error_summary")
            or self._summarize_text(record.output or record.error or self.read_log(task_id))
            or "<no output yet>"
        )
        lines = [
            f"{record.task_id} [{record.status}]",
            f"session={record.session_id or '-'} agent={metadata.get('agent_type') or '-'}",
            f"prompt={self._one_line(record.prompt, 240)}",
            "summary:",
            str(body),
        ]
        if worktree := metadata.get("worktree_path"):
            lines.insert(2, f"worktree={worktree}")
        return "\n".join(lines)

    def read_log(self, task_id: str) -> str:
        record = self.get(task_id)
        if record is None or not record.log_path:
            return ""
        path = Path(record.log_path)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8", errors="replace")

    @staticmethod
    def _last_log_line(record: TaskRecord) -> str:
        if not record.log_path:
            return ""
        path = Path(record.log_path)
        if not path.exists():
            return ""
        lines = [line.strip() for line in path.read_text(encoding="utf-8", errors="replace").splitlines()]
        return next((line for line in reversed(lines) if line), "")

    def _load(self, path: Path) -> TaskRecord:
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("error", "")
        data.setdefault("session_id", "")
        data.setdefault("log_path", str(self.tasks_dir / f"{path.stem}.log"))
        data.setdefault("metadata", {})
        return TaskRecord(**data)

    @classmethod
    def _summarize_text(cls, text: str, *, max_chars: int = 1200) -> str:
        normalized = text.strip()
        if not normalized:
            return ""
        if len(normalized) <= max_chars:
            return normalized
        head = normalized[: max_chars // 2].rstrip()
        tail = normalized[-max_chars // 2 :].lstrip()
        return f"{head}\n\n[... task output truncated ...]\n\n{tail}"

    @staticmethod
    def _one_line(text: str, max_chars: int) -> str:
        line = " ".join(text.split())
        if len(line) <= max_chars:
            return line
        return line[: max_chars - 3] + "..."
