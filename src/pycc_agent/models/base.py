from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Protocol

from pycc_agent.events import ModelResponse, ModelStreamEvent, TranscriptEvent


class ModelProviderError(RuntimeError):
    def __init__(self, message: str, *, category: str = "unknown", retryable: bool = False):
        super().__init__(message)
        self.category = category
        self.retryable = retryable


class ModelProvider(Protocol):
    name: str

    def query(self, messages: list[TranscriptEvent], tools: list[dict[str, Any]]) -> ModelResponse:
        ...

    def stream(
        self,
        messages: list[TranscriptEvent],
        tools: list[dict[str, Any]],
    ) -> Iterable[ModelStreamEvent]:
        ...
