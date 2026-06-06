from __future__ import annotations

import json
import time
from collections.abc import Iterable
from typing import Any

import litellm

from pycc_agent.config import ProviderConfig
from pycc_agent.events import ModelResponse, ModelStreamEvent, ToolCall, TranscriptEvent
from pycc_agent.models.base import ModelProviderError


class LiteLLMProvider:
    name = "litellm"

    def __init__(self, config: ProviderConfig):
        self.config = config

    def query(self, messages: list[TranscriptEvent], tools: list[dict[str, Any]]) -> ModelResponse:
        attempts = max(1, self.config.retry_attempts)
        last_error: ModelProviderError | None = None
        for attempt in range(1, attempts + 1):
            try:
                return self._query_once(messages, tools)
            except Exception as exc:
                error = self._classify_error(exc)
                last_error = error
                if not error.retryable or attempt == attempts:
                    raise error from exc
                time.sleep(min(2 ** (attempt - 1), 8))
        raise last_error or ModelProviderError("Unknown model provider failure")

    def stream(
        self,
        messages: list[TranscriptEvent],
        tools: list[dict[str, Any]],
    ) -> Iterable[ModelStreamEvent]:
        attempts = max(1, self.config.retry_attempts)
        last_error: ModelProviderError | None = None
        for attempt in range(1, attempts + 1):
            try:
                yield from self._stream_once(messages, tools)
                return
            except Exception as exc:
                error = self._classify_error(exc)
                last_error = error
                if not error.retryable or attempt == attempts:
                    raise error from exc
                time.sleep(min(2 ** (attempt - 1), 8))
        raise last_error or ModelProviderError("Unknown model provider failure")

    def _query_once(self, messages: list[TranscriptEvent], tools: list[dict[str, Any]]) -> ModelResponse:
        kwargs = dict(self.config.model_kwargs)
        if self.config.base_url:
            kwargs["api_base"] = self.config.base_url
        if api_key := self.config.resolved_api_key():
            kwargs["api_key"] = api_key
        if self.config.timeout is not None:
            kwargs["timeout"] = self.config.timeout
        if self.config.max_output_tokens is not None:
            kwargs.setdefault("max_tokens", self.config.max_output_tokens)
        response = litellm.completion(
            model=self.config.model,
            messages=self._to_api_messages(messages),
            tools=tools if self.config.supports_tool_calls else None,
            **kwargs,
        )
        message = response.choices[0].message
        tool_calls = self._parse_tool_calls(message)
        raw = self._model_dump(response)
        usage = self._usage(raw)
        return ModelResponse(
            content=message.content or "",
            tool_calls=tool_calls,
            raw=raw,
            usage=usage,
            cost=self._cost(response, raw, usage),
        )

    def _stream_once(
        self,
        messages: list[TranscriptEvent],
        tools: list[dict[str, Any]],
    ) -> Iterable[ModelStreamEvent]:
        kwargs = dict(self.config.model_kwargs)
        if self.config.base_url:
            kwargs["api_base"] = self.config.base_url
        if api_key := self.config.resolved_api_key():
            kwargs["api_key"] = api_key
        if self.config.timeout is not None:
            kwargs["timeout"] = self.config.timeout
        if self.config.max_output_tokens is not None:
            kwargs.setdefault("max_tokens", self.config.max_output_tokens)
        stream = litellm.completion(
            model=self.config.model,
            messages=self._to_api_messages(messages),
            tools=tools if self.config.supports_tool_calls else None,
            stream=True,
            **kwargs,
        )
        content_parts: list[str] = []
        tool_chunks: dict[int, dict[str, Any]] = {}
        raw_chunks: list[dict[str, Any]] = []
        usage: dict[str, Any] = {}
        response_cost = 0.0
        for chunk in stream:
            raw = self._model_dump(chunk)
            if raw:
                raw_chunks.append(raw)
                if raw_usage := self._usage(raw):
                    usage.update(raw_usage)
                if raw.get("response_cost") or raw.get("cost"):
                    response_cost += float(raw.get("response_cost") or raw.get("cost") or 0.0)
            delta = self._chunk_delta(chunk)
            text = self._delta_content(delta)
            if text:
                content_parts.append(text)
                yield ModelStreamEvent(type="delta", content=text, raw=raw)
            self._merge_tool_call_deltas(tool_chunks, self._delta_tool_calls(delta))

        response = ModelResponse(
            content="".join(content_parts),
            tool_calls=self._tool_calls_from_chunks(tool_chunks),
            raw={"chunks": raw_chunks},
            usage=usage,
            cost=response_cost or self._cost_from_usage(usage),
        )
        yield ModelStreamEvent(type="stop", response=response)

    def _parse_tool_calls(self, message: Any) -> list[ToolCall]:
        tool_calls = []
        for call in getattr(message, "tool_calls", None) or []:
            args = call.function.arguments
            if isinstance(args, str):
                try:
                    parsed = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    parsed = {"_raw_arguments": args}
            else:
                parsed = args or {}
            tool_calls.append(ToolCall(id=call.id, name=call.function.name, input=parsed))
        return tool_calls

    def _cost(self, response: Any, raw: dict[str, Any], usage: dict[str, Any]) -> float:
        explicit = raw.get("response_cost") or raw.get("cost")
        if explicit is not None:
            return float(explicit)
        hidden = raw.get("_hidden_params") or {}
        if hidden.get("response_cost") is not None:
            return float(hidden["response_cost"])
        try:
            value = litellm.completion_cost(completion_response=response)
            if value is not None:
                return float(value)
        except Exception:
            pass
        prompt_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        input_cost = self.config.input_cost_per_million or 0.0
        output_cost = self.config.output_cost_per_million or 0.0
        return (prompt_tokens * input_cost + completion_tokens * output_cost) / 1_000_000

    def _cost_from_usage(self, usage: dict[str, Any]) -> float:
        prompt_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        input_cost = self.config.input_cost_per_million or 0.0
        output_cost = self.config.output_cost_per_million or 0.0
        return (prompt_tokens * input_cost + completion_tokens * output_cost) / 1_000_000

    @staticmethod
    def _chunk_delta(chunk: Any) -> Any:
        try:
            return chunk.choices[0].delta
        except Exception:
            if isinstance(chunk, dict):
                choices = chunk.get("choices") or []
                if choices:
                    return choices[0].get("delta") or choices[0].get("message") or {}
            return {}

    @staticmethod
    def _delta_content(delta: Any) -> str:
        if isinstance(delta, dict):
            return str(delta.get("content") or "")
        return str(getattr(delta, "content", "") or "")

    @staticmethod
    def _delta_tool_calls(delta: Any) -> list[Any]:
        if isinstance(delta, dict):
            return list(delta.get("tool_calls") or [])
        return list(getattr(delta, "tool_calls", None) or [])

    @staticmethod
    def _merge_tool_call_deltas(target: dict[int, dict[str, Any]], deltas: list[Any]) -> None:
        for position, delta in enumerate(deltas):
            data = delta if isinstance(delta, dict) else _object_to_dict(delta)
            index = int(data.get("index") if data.get("index") is not None else position)
            current = target.setdefault(index, {"id": "", "name": "", "arguments": ""})
            if data.get("id"):
                current["id"] = str(data["id"])
            function = data.get("function") or {}
            if not isinstance(function, dict):
                function = _object_to_dict(function)
            if function.get("name"):
                current["name"] += str(function["name"]) if current["name"] and function["name"] != current["name"] else str(function["name"])
                if current["name"].count(str(function["name"])) > 1:
                    current["name"] = str(function["name"])
            if function.get("arguments"):
                current["arguments"] += str(function["arguments"])

    @staticmethod
    def _tool_calls_from_chunks(chunks: dict[int, dict[str, Any]]) -> list[ToolCall]:
        calls: list[ToolCall] = []
        for index in sorted(chunks):
            chunk = chunks[index]
            name = str(chunk.get("name") or "")
            if not name:
                continue
            args = str(chunk.get("arguments") or "")
            try:
                parsed = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                parsed = {"_raw_arguments": args}
            calls.append(ToolCall(id=str(chunk.get("id") or f"call_{index}"), name=name, input=parsed))
        return calls

    @staticmethod
    def _usage(raw: dict[str, Any]) -> dict[str, Any]:
        usage = raw.get("usage") or {}
        if hasattr(usage, "model_dump"):
            usage = usage.model_dump()
        return dict(usage)

    @staticmethod
    def _model_dump(response: Any) -> dict[str, Any]:
        if hasattr(response, "model_dump"):
            return response.model_dump()
        if isinstance(response, dict):
            return response
        return {}

    @staticmethod
    def _to_api_message(event: TranscriptEvent) -> dict[str, Any]:
        if event.role == "event":
            label = event.type.replace("_", " ")
            return {
                "role": "system",
                "content": f"Session {label}:\n{event.content}",
            }
        if event.role == "tool":
            return {
                "role": "tool",
                "tool_call_id": event.extra.get("tool_call_id", event.id),
                "content": str(event.content),
            }
        message = {"role": event.role, "content": str(event.content)}
        if event.role == "assistant":
            tool_calls = event.extra.get("tool_calls") or []
            if tool_calls:
                message["tool_calls"] = [LiteLLMProvider._to_api_tool_call(call) for call in tool_calls]
        return message

    @classmethod
    def _to_api_messages(cls, events: list[TranscriptEvent]) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        pending_tool_call_ids: list[str] = []

        def close_pending() -> None:
            while pending_tool_call_ids:
                tool_call_id = pending_tool_call_ids.pop(0)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": "Tool call did not produce a result before the next user turn.",
                    }
                )

        for event in events:
            if event.role == "event" and event.type not in {"compact_boundary", "compact_recovery"}:
                continue
            if event.role not in {"system", "user", "assistant", "tool", "event"}:
                continue
            if event.role in {"system", "user", "assistant", "event"}:
                close_pending()
            if event.role == "tool":
                tool_call_id = str(event.extra.get("tool_call_id", event.id))
                if tool_call_id not in pending_tool_call_ids:
                    continue
                messages.append(cls._to_api_message(event))
                pending_tool_call_ids.remove(tool_call_id)
                continue

            message = cls._to_api_message(event)
            messages.append(message)
            if event.role == "assistant":
                pending_tool_call_ids = [
                    str(call.get("id") or "")
                    for call in message.get("tool_calls", [])
                    if call.get("id")
                ]

        close_pending()
        return messages

    @staticmethod
    def _to_api_tool_call(call: Any) -> dict[str, Any]:
        data = call.model_dump() if hasattr(call, "model_dump") else dict(call)
        return {
            "id": str(data.get("id") or ""),
            "type": "function",
            "function": {
                "name": str(data.get("name") or ""),
                "arguments": json.dumps(data.get("input") or {}, ensure_ascii=False),
            },
        }

    @staticmethod
    def _classify_error(exc: Exception) -> ModelProviderError:
        name = type(exc).__name__.lower()
        text = str(exc)
        lowered = text.lower()
        if "auth" in name or "api key" in lowered or "unauthorized" in lowered:
            return ModelProviderError(text, category="auth", retryable=False)
        if "rate" in name or "rate limit" in lowered or "429" in lowered:
            return ModelProviderError(text, category="rate_limit", retryable=True)
        if "timeout" in name or "timed out" in lowered:
            return ModelProviderError(text, category="timeout", retryable=True)
        if "context" in lowered and ("length" in lowered or "window" in lowered):
            return ModelProviderError(text, category="context_length", retryable=False)
        if "tool_call" in lowered or "tool call" in lowered or "role 'tool'" in lowered or "role=tool" in lowered:
            return ModelProviderError(text, category="tool_protocol", retryable=False)
        if "badrequest" in name or "invalid" in lowered:
            return ModelProviderError(text, category="invalid_request", retryable=False)
        if "connection" in name or "serviceunavailable" in name or "overloaded" in lowered:
            return ModelProviderError(text, category="transient", retryable=True)
        return ModelProviderError(text, category="unknown", retryable=False)


def _object_to_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        dumped = value.model_dump()
        return dumped if isinstance(dumped, dict) else {}
    data: dict[str, Any] = {}
    for name in ["index", "id", "type", "function", "name", "arguments", "content", "tool_calls"]:
        if hasattr(value, name):
            data[name] = getattr(value, name)
    return data
