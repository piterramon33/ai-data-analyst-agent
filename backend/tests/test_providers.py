"""Provider selection and the pure request/response translation of each adapter.

None of these tests call a real API: there is no API key on the test machine.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.llm.anthropic_provider import (
    parse_anthropic_response,
    to_anthropic_messages,
    to_anthropic_tools,
)
from app.llm.base import LLMProvider, Message, ToolCall, ToolSpec
from app.llm.ollama_provider import parse_ollama_response, to_ollama_messages
from app.llm.openai_provider import parse_openai_response, to_openai_messages, to_openai_tools
from app.llm.registry import (
    available_providers,
    get_provider,
    register_provider,
    resolve_provider,
)
from tests.conftest import make_settings

HISTORY = [
    Message(role="user", content="How many orders?"),
    Message(
        role="assistant",
        content="Let me check.",
        tool_calls=[
            ToolCall("t1", "list_tables", {}),
            ToolCall("t2", "run_sql", {"sql": "SELECT COUNT(*) FROM orders"}),
        ],
    ),
    Message(role="tool", content='{"tables": []}', tool_call_id="t1", tool_name="list_tables"),
    Message(
        role="tool",
        content='{"error": "x"}',
        tool_call_id="t2",
        tool_name="run_sql",
        is_error=True,
    ),
]


# --------------------------------------------------------------------------- registry


def test_builtin_providers_are_listed() -> None:
    assert {"anthropic", "openai", "gemini", "ollama", "fake"} <= set(available_providers())


def test_default_model_for_anthropic_is_sonnet(tmp_path: Path) -> None:
    provider = get_provider(
        make_settings(tmp_path, llm_provider="anthropic", anthropic_api_key="sk-test")
    )
    assert provider.name == "anthropic"
    assert provider.model == "claude-sonnet-5-5"


def test_llm_model_overrides_the_default(tmp_path: Path) -> None:
    provider = get_provider(
        make_settings(
            tmp_path,
            llm_provider="anthropic",
            anthropic_api_key="sk-test",
            llm_model="claude-opus-5-5",
        )
    )
    assert provider.model == "claude-opus-5-5"


@pytest.mark.parametrize(
    ("name", "key_field"), [("anthropic", "anthropic_api_key"), ("openai", "openai_api_key")]
)
def test_llm_max_retries_reaches_the_sdk_client(tmp_path: Path, name: str, key_field: str) -> None:
    settings = make_settings(tmp_path, llm_provider=name, llm_max_retries=6, **{key_field: "k"})
    provider = get_provider(settings)
    assert provider._client.max_retries == 6  # type: ignore[attr-defined]


def test_missing_key_falls_back_to_fake_with_a_notice(tmp_path: Path) -> None:
    provider, notice = resolve_provider(make_settings(tmp_path, llm_provider="anthropic"))
    assert provider.name == "fake"
    assert notice and "ANTHROPIC_API_KEY" in notice


def test_missing_key_without_fallback_raises(tmp_path: Path) -> None:
    from app.llm.base import LLMError

    with pytest.raises(LLMError):
        resolve_provider(make_settings(tmp_path, llm_provider="openai", llm_fallback_to_fake=False))


def test_unknown_provider_is_rejected(tmp_path: Path) -> None:
    from app.llm.base import LLMError

    with pytest.raises(LLMError):
        get_provider(make_settings(tmp_path, llm_provider="nope"))


def test_custom_providers_can_be_registered(tmp_path: Path) -> None:
    class Echo(LLMProvider):
        name = "echo"
        default_model = "echo-1"

        async def complete(self, **_):  # pragma: no cover - not called
            raise NotImplementedError

    register_provider("echo", lambda settings: Echo(settings.llm_model or None))
    provider = get_provider(make_settings(tmp_path, llm_provider="echo"))
    assert provider.name == "echo" and provider.model == "echo-1"


# --------------------------------------------------------------------------- anthropic


def test_anthropic_merges_tool_results_and_sets_a_cache_breakpoint() -> None:
    out = to_anthropic_messages(HISTORY)
    assert [m["role"] for m in out] == ["user", "assistant", "user"]
    assistant = out[1]["content"]
    assert assistant[0] == {"type": "text", "text": "Let me check."}
    assert [b["type"] for b in assistant[1:]] == ["tool_use", "tool_use"]
    results = out[2]["content"]
    assert [b["tool_use_id"] for b in results] == ["t1", "t2"]
    assert results[1]["is_error"] is True
    assert results[-1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in results[0]


def test_anthropic_replays_raw_assistant_content_unchanged() -> None:
    raw = [
        {"type": "thinking", "thinking": "plan", "signature": "sig"},
        {"type": "tool_use", "id": "t1", "name": "list_tables", "input": {}},
    ]
    msg = Message(
        role="assistant",
        tool_calls=[ToolCall("t1", "list_tables", {})],
        raw=raw,
        raw_provider="anthropic",
    )
    out = to_anthropic_messages([Message(role="user", content="q"), msg])
    assert out[1]["content"] == raw


def test_anthropic_tools_shape() -> None:
    spec = ToolSpec("run_sql", "Run SQL", {"type": "object", "properties": {}})
    assert to_anthropic_tools([spec]) == [
        {"name": "run_sql", "description": "Run SQL", "input_schema": spec.parameters}
    ]


def test_parse_anthropic_response() -> None:
    response = SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking="I should count.", signature="s"),
            SimpleNamespace(type="text", text="Counting."),
            SimpleNamespace(type="tool_use", id="t9", name="run_sql", input={"sql": "SELECT 1"}),
        ],
        stop_reason="tool_use",
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        model="claude-sonnet-5-5",
    )
    # SimpleNamespace blocks are not pydantic models; give them a dict form.
    for block in response.content:
        block.model_dump = lambda b=block, **_: dict(vars(b))
    parsed = parse_anthropic_response(response)
    assert parsed.text == "Counting."
    assert parsed.thinking == "I should count."
    assert parsed.stop_reason == "tool_use"
    assert parsed.tool_calls == [ToolCall("t9", "run_sql", {"sql": "SELECT 1"})]
    assert parsed.usage == {"input_tokens": 10, "output_tokens": 5}
    assert parsed.raw[0]["type"] == "thinking"


def test_anthropic_usage_counts_cached_input() -> None:
    usage = SimpleNamespace(
        input_tokens=8,
        cache_creation_input_tokens=1200,
        cache_read_input_tokens=3000,
        output_tokens=50,
    )
    response = SimpleNamespace(content=[], stop_reason="end_turn", usage=usage, model="m")
    assert parse_anthropic_response(response).usage == {"input_tokens": 4208, "output_tokens": 50}


@pytest.mark.parametrize(
    ("api_stop", "expected"),
    [
        ("end_turn", "end_turn"),
        ("max_tokens", "max_tokens"),
        ("refusal", "refusal"),
        ("pause_turn", "pause"),
    ],
)
def test_anthropic_stop_reasons(api_stop: str, expected: str) -> None:
    response = SimpleNamespace(content=[], stop_reason=api_stop, usage=None, model="m")
    assert parse_anthropic_response(response).stop_reason == expected


# --------------------------------------------------------------------------- openai


def test_openai_messages() -> None:
    out = to_openai_messages("system prompt", HISTORY)
    assert out[0] == {"role": "system", "content": "system prompt"}
    assert out[2]["tool_calls"][1]["function"] == {
        "name": "run_sql",
        "arguments": '{"sql": "SELECT COUNT(*) FROM orders"}',
    }
    assert [m["role"] for m in out[3:]] == ["tool", "tool"]
    assert out[4]["tool_call_id"] == "t2"


def test_openai_tools_shape() -> None:
    spec = ToolSpec("x", "d", {"type": "object"})
    assert to_openai_tools([spec])[0]["function"]["parameters"] == {"type": "object"}


def test_parse_openai_response() -> None:
    tool_call = SimpleNamespace(
        id="call_1", function=SimpleNamespace(name="run_sql", arguments='{"sql": "SELECT 1"}')
    )
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=None, tool_calls=[tool_call]),
                finish_reason="tool_calls",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=4),
        model="gpt",
    )
    parsed = parse_openai_response(response)
    assert parsed.stop_reason == "tool_use"
    assert parsed.tool_calls == [ToolCall("call_1", "run_sql", {"sql": "SELECT 1"})]
    assert parsed.usage == {"input_tokens": 3, "output_tokens": 4}


def test_openai_invalid_tool_json_is_kept_for_the_error_message() -> None:
    tool_call = SimpleNamespace(id="c", function=SimpleNamespace(name="run_sql", arguments="{bad"))
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="", tool_calls=[tool_call]),
                finish_reason="tool_calls",
            )
        ],
        usage=None,
        model="gpt",
    )
    assert parse_openai_response(response).tool_calls[0].arguments == {"__invalid_json__": "{bad"}


# --------------------------------------------------------------------------- ollama


def test_ollama_messages_and_response() -> None:
    out = to_ollama_messages("sys", HISTORY)
    assert out[2]["tool_calls"][0] == {"function": {"name": "list_tables", "arguments": {}}}
    assert out[3] == {"role": "tool", "content": '{"tables": []}', "tool_name": "list_tables"}
    parsed = parse_ollama_response(
        {
            "model": "qwen3",
            "message": {
                "content": "",
                "thinking": "hmm",
                "tool_calls": [{"function": {"name": "list_tables", "arguments": {}}}],
            },
            "prompt_eval_count": 7,
            "eval_count": 2,
        }
    )
    assert parsed.stop_reason == "tool_use"
    assert parsed.tool_calls[0].name == "list_tables"
    assert parsed.tool_calls[0].id.startswith("call_")
    assert parsed.thinking == "hmm"
    assert parsed.usage == {"input_tokens": 7, "output_tokens": 2}
