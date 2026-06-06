from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from typing import Any

from pycc_agent.events import ModelResponse, ModelStreamEvent, TranscriptEvent


class ScriptedModelProvider:
    name = "scripted"

    def __init__(self, responses: list[ModelResponse]):
        self.responses = deque(responses)

    def query(self, messages: list[TranscriptEvent], tools: list[dict[str, Any]]) -> ModelResponse:
        if not self.responses:
            return ModelResponse(content="Done")
        return self.responses.popleft()

    def stream(
        self,
        messages: list[TranscriptEvent],
        tools: list[dict[str, Any]],
    ) -> Iterable[ModelStreamEvent]:
        response = self.query(messages, tools)
        if response.content:
            for chunk in _chunks(response.content):
                yield ModelStreamEvent(type="delta", content=chunk)
        yield ModelStreamEvent(type="stop", response=response)


def _chunks(text: str, size: int = 24) -> Iterable[str]:
    for index in range(0, len(text), size):
        yield text[index : index + size]
