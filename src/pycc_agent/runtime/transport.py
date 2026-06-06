from __future__ import annotations

from typing import Any, Protocol


class SessionTransport(Protocol):
    name: str

    def emit(self, event: str, payload: dict[str, Any]) -> None:
        ...


class LocalSessionTransport:
    name = "local"

    def __init__(self):
        self.events: list[tuple[str, dict[str, Any]]] = []

    def emit(self, event: str, payload: dict[str, Any]) -> None:
        self.events.append((event, payload))
