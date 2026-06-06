from __future__ import annotations

from pycc_agent.config import ConfigManager, ProviderConfig
from pycc_agent.events import ToolCall, TranscriptEvent
from pycc_agent.models import ModelProviderError, ScriptedModelProvider, litellm_provider
from pycc_agent.models.litellm_provider import LiteLLMProvider


class _FakeFunction:
    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments


class _FakeToolCall:
    def __init__(self, name: str, arguments: str):
        self.id = "call_1"
        self.function = _FakeFunction(name, arguments)


class _FakeMessage:
    def __init__(self):
        self.content = "use tool"
        self.tool_calls = [_FakeToolCall("Read", '{"path": "README.md"}')]


class _FakeChoice:
    def __init__(self):
        self.message = _FakeMessage()


class _FakeResponse:
    choices = [_FakeChoice()]

    def model_dump(self):
        return {"usage": {"prompt_tokens": 1000, "completion_tokens": 500}}


class _FakeDelta:
    def __init__(self, content: str = "", tool_calls: list | None = None):
        self.content = content
        self.tool_calls = tool_calls or []


class _FakeStreamChoice:
    def __init__(self, delta):
        self.delta = delta


class _FakeStreamChunk:
    def __init__(self, delta):
        self.choices = [_FakeStreamChoice(delta)]

    def model_dump(self):
        return {}


class _FakeStreamToolFunction:
    def __init__(self, name: str | None = None, arguments: str | None = None):
        self.name = name
        self.arguments = arguments


class _FakeStreamToolCall:
    def __init__(self, index: int, call_id: str | None = None, name: str | None = None, arguments: str | None = None):
        self.index = index
        self.id = call_id
        self.function = _FakeStreamToolFunction(name=name, arguments=arguments)


def test_litellm_provider_normalizes_usage_cost_and_tool_calls(monkeypatch) -> None:
    monkeypatch.setattr(litellm_provider.litellm, "completion", lambda **_kwargs: _FakeResponse())
    monkeypatch.setattr(litellm_provider.litellm, "completion_cost", lambda **_kwargs: None)
    provider = LiteLLMProvider(
        ProviderConfig(
            name="test",
            model="openai/test",
            input_cost_per_million=1.0,
            output_cost_per_million=2.0,
        )
    )

    response = provider.query([TranscriptEvent(role="user", content="hi")], [])

    assert response.content == "use tool"
    assert response.tool_calls[0].name == "Read"
    assert response.tool_calls[0].input == {"path": "README.md"}
    assert response.usage == {"prompt_tokens": 1000, "completion_tokens": 500}
    assert response.cost == 0.002


def test_litellm_provider_streams_content_and_tool_call_chunks(monkeypatch) -> None:
    chunks = [
        _FakeStreamChunk(_FakeDelta(content="hello ")),
        _FakeStreamChunk(_FakeDelta(content="world")),
        _FakeStreamChunk(
            _FakeDelta(
                tool_calls=[
                    _FakeStreamToolCall(0, call_id="call_1", name="Read", arguments='{"path"')
                ]
            )
        ),
        _FakeStreamChunk(
            _FakeDelta(tool_calls=[_FakeStreamToolCall(0, arguments=': "README.md"}')])
        ),
    ]
    monkeypatch.setattr(litellm_provider.litellm, "completion", lambda **_kwargs: iter(chunks))
    provider = LiteLLMProvider(ProviderConfig(name="test", model="openai/test"))

    events = list(provider.stream([TranscriptEvent(role="user", content="hi")], []))

    assert [event.content for event in events if event.type == "delta"] == ["hello ", "world"]
    final = events[-1].response
    assert final is not None
    assert final.content == "hello world"
    assert final.tool_calls[0].id == "call_1"
    assert final.tool_calls[0].name == "Read"
    assert final.tool_calls[0].input == {"path": "README.md"}


def test_litellm_provider_replays_assistant_tool_calls_for_openai_messages() -> None:
    event = TranscriptEvent(
        role="assistant",
        content="",
        extra={"tool_calls": [ToolCall(id="call_1", name="Read", input={"path": "README.md"}).model_dump()]},
    )

    message = LiteLLMProvider._to_api_message(event)

    assert message["role"] == "assistant"
    assert message["tool_calls"] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "Read", "arguments": '{"path": "README.md"}'},
        }
    ]


def test_litellm_provider_closes_incomplete_tool_call_sequences() -> None:
    events = [
        TranscriptEvent(role="user", content="start"),
        TranscriptEvent(
            role="assistant",
            content="running tools",
            extra={
                "tool_calls": [
                    ToolCall(id="call_1", name="Read", input={"path": "README.md"}).model_dump(),
                    ToolCall(id="call_2", name="Bash", input={"command": "git status"}).model_dump(),
                ]
            },
        ),
        TranscriptEvent(
            role="tool",
            content="read ok",
            extra={"tool_call_id": "call_1", "tool_name": "Read"},
        ),
        TranscriptEvent(role="user", content="next turn"),
    ]

    messages = LiteLLMProvider._to_api_messages(events)

    assert messages[1]["role"] == "assistant"
    assert messages[2]["role"] == "tool"
    assert messages[2]["tool_call_id"] == "call_1"
    assert messages[3]["role"] == "tool"
    assert messages[3]["tool_call_id"] == "call_2"
    assert "did not produce a result" in messages[3]["content"]
    assert messages[4] == {"role": "user", "content": "next turn"}


def test_litellm_provider_maps_compact_events_to_system_messages() -> None:
    events = [
        TranscriptEvent(role="system", content="base prompt"),
        TranscriptEvent(role="event", type="compact_boundary", content="summary of previous work"),
        TranscriptEvent(role="event", type="compact_recovery", content="memory and recent files"),
        TranscriptEvent(role="event", type="permission_decision", content="allow"),
        TranscriptEvent(role="user", content="continue"),
    ]

    messages = LiteLLMProvider._to_api_messages(events)

    assert [message["role"] for message in messages] == ["system", "system", "system", "user"]
    assert "summary of previous work" in messages[1]["content"]
    assert "memory and recent files" in messages[2]["content"]
    assert messages[-1]["content"] == "continue"


def test_litellm_provider_classifies_model_errors(monkeypatch) -> None:
    def fail(**_kwargs):
        raise TimeoutError("request timed out")

    monkeypatch.setattr(litellm_provider.litellm, "completion", fail)
    monkeypatch.setattr(litellm_provider.time, "sleep", lambda _seconds: None)
    provider = LiteLLMProvider(ProviderConfig(name="test", model="openai/test", retry_attempts=2))

    try:
        provider.query([TranscriptEvent(role="user", content="hi")], [])
    except ModelProviderError as exc:
        assert exc.category == "timeout"
        assert exc.retryable
    else:
        raise AssertionError("Expected ModelProviderError")


def test_litellm_provider_classifies_tool_protocol_errors() -> None:
    error = LiteLLMProvider._classify_error(
        ValueError("Messages with role 'tool' must be a response to a preceding message with 'tool_calls'")
    )

    assert error.category == "tool_protocol"
    assert not error.retryable


def test_deepseek_provider_profile_is_normalized_on_read(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PYCC_AGENT_HOME", str(tmp_path / "global-home"))
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://deepseek.example/v1")
    config = ConfigManager.create(tmp_path)
    config.upsert_provider(ProviderConfig(name="deepseekv4pro", model="deepseek-v4-pro"), activate=True)

    active = config.active_provider()

    assert active is not None
    assert active.model == "openai/deepseek-v4-pro"
    assert active.base_url == "https://deepseek.example/v1"
    assert active.api_key_env == "DEEPSEEK_API_KEY"
    assert "deepseek" in active.tags


def test_scripted_provider_still_returns_fallback_response() -> None:
    provider = ScriptedModelProvider([])

    assert provider.query([], []).content == "Done"
