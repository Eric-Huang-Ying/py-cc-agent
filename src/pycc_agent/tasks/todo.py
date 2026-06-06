from __future__ import annotations

import hashlib
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from pycc_agent.serde import read_yaml, write_yaml

TodoStatus = Literal["pending", "in_progress", "completed", "cancelled"]
TodoPriority = Literal["low", "medium", "high"]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class TodoItem(BaseModel):
    id: str
    content: str
    status: TodoStatus = "pending"
    priority: TodoPriority = "medium"
    created_at: str = Field(default_factory=_now)
    updated_at: str = Field(default_factory=_now)
    source_session_id: str = ""
    source_task_id: str = ""

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("todo id cannot be empty")
        return value

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("todo content cannot be empty")
        return value


class TodoStore:
    def __init__(self, tasks_dir: Path):
        self.tasks_dir = tasks_dir
        self.path = tasks_dir / "todo.yaml"

    def list(self) -> list[TodoItem]:
        data = read_yaml(self.path, {"todos": []})
        raw_todos = data.get("todos", []) if isinstance(data, dict) else data
        if not isinstance(raw_todos, list):
            return []
        items: list[TodoItem] = []
        for index, raw in enumerate(raw_todos, start=1):
            try:
                normalized = self._normalize_raw_item(raw, index=index, existing_by_content={}, existing_by_id={})
                items.append(TodoItem(**normalized))
            except Exception:
                continue
        return items

    def replace(
        self,
        raw_todos: list[Any],
        *,
        source_session_id: str = "",
        source_task_id: str = "",
    ) -> list[TodoItem]:
        previous = self.list()
        existing_by_id = {item.id: item for item in previous}
        existing_by_content = {item.content: item for item in previous}
        items: list[TodoItem] = []
        now = _now()
        for index, raw in enumerate(raw_todos, start=1):
            normalized = self._normalize_raw_item(
                raw,
                index=index,
                existing_by_content=existing_by_content,
                existing_by_id=existing_by_id,
            )
            existing = existing_by_id.get(normalized["id"]) or existing_by_content.get(normalized["content"])
            normalized["created_at"] = normalized.get("created_at") or (existing.created_at if existing else now)
            normalized["updated_at"] = now
            if not normalized.get("source_session_id"):
                normalized["source_session_id"] = source_session_id or (existing.source_session_id if existing else "")
            if not normalized.get("source_task_id"):
                normalized["source_task_id"] = source_task_id or (existing.source_task_id if existing else "")
            items.append(TodoItem(**normalized))
        self._validate_collection(items)
        self._write(items)
        return items

    def clear(self) -> None:
        self._write([])

    def summary(self, items: list[TodoItem] | None = None) -> dict[str, Any]:
        items = self.list() if items is None else items
        counts = Counter(item.status for item in items)
        active = next((item for item in items if item.status == "in_progress"), None)
        return {
            "total": len(items),
            "pending": counts.get("pending", 0),
            "in_progress": counts.get("in_progress", 0),
            "completed": counts.get("completed", 0),
            "cancelled": counts.get("cancelled", 0),
            "current": active.content if active else "",
            "path": str(self.path),
        }

    def render(self) -> str:
        items = self.list()
        if not items:
            return "No todos."
        summary = self.summary(items)
        lines = [
            (
                "Todos: "
                f"{summary['total']} total, {summary['pending']} pending, "
                f"{summary['in_progress']} in_progress, {summary['completed']} completed, "
                f"{summary['cancelled']} cancelled"
            )
        ]
        for item in items:
            marker = {
                "pending": " ",
                "in_progress": ">",
                "completed": "x",
                "cancelled": "-",
            }[item.status]
            lines.append(f"[{marker}] {item.id} ({item.priority}, {item.status}) {item.content}")
        lines.append(f"path={self.path}")
        return "\n".join(lines)

    def _normalize_raw_item(
        self,
        raw: Any,
        *,
        index: int,
        existing_by_content: dict[str, TodoItem],
        existing_by_id: dict[str, TodoItem],
    ) -> dict[str, Any]:
        if isinstance(raw, str):
            raw = {"content": raw}
        if not isinstance(raw, dict):
            raise ValueError(f"todo #{index} must be an object or string")
        content = str(raw.get("content", "")).strip()
        item_id = str(raw.get("id") or "").strip()
        if not item_id and content in existing_by_content:
            item_id = existing_by_content[content].id
        if not item_id:
            item_id = self._generated_id(content, index)
        existing = existing_by_id.get(item_id) or existing_by_content.get(content)
        return {
            "id": item_id,
            "content": content,
            "status": raw.get("status") or "pending",
            "priority": raw.get("priority") or "medium",
            "created_at": raw.get("created_at") or (existing.created_at if existing else ""),
            "updated_at": raw.get("updated_at") or "",
            "source_session_id": raw.get("source_session_id") or "",
            "source_task_id": raw.get("source_task_id") or "",
        }

    @staticmethod
    def _generated_id(content: str, index: int) -> str:
        digest = hashlib.sha1(f"{index}:{content}".encode()).hexdigest()[:10]
        return f"todo_{digest}"

    @staticmethod
    def _validate_collection(items: list[TodoItem]) -> None:
        ids = [item.id for item in items]
        duplicate_ids = sorted(item_id for item_id, count in Counter(ids).items() if count > 1)
        if duplicate_ids:
            raise ValueError(f"duplicate todo ids: {', '.join(duplicate_ids)}")
        active = [item for item in items if item.status == "in_progress"]
        if len(active) > 1:
            labels = ", ".join(item.id for item in active)
            raise ValueError(f"only one todo can be in_progress: {labels}")

    def _write(self, items: list[TodoItem]) -> None:
        write_yaml(
            self.path,
            {
                "version": 1,
                "updated_at": _now(),
                "todos": [item.model_dump(mode="json") for item in items],
            },
        )
