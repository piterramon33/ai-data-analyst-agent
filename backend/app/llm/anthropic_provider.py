"""Anthropic (Claude) provider, the default.

Notes for the current models (claude-sonnet-5-5 by default):
- Adaptive thinking is on; we ask for summarized thinking so the UI can show it.
  Thinking can't be disabled on these models and sampling parameters are rejected,
  so neither is sent. Depth is controlled with ``output_config.effort``.
- Only ``tool_choice: auto`` is allowed, which is the API default, so it is not sent.
- Assistant content (thinking blocks included) is replayed exactly as received.
- Server-side refusal fallback (``fallbacks: "default"``) is on by default and can be
  turned off with ANTHROPIC_REFUSAL_FALLBACK=off.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from app.config import Settings
from app.llm.base import LLMError, LLMProvider, LLMResponse, Message, StopReason, ToolCall, ToolSpec

FALLBACK_BETA = "server-side-fallback-2026-07-01"

_STOP_REASONS: dict[str, StopReason] = {
    "end_turn": "end_turn",
    "stop_sequence": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "model_context_window_exceeded": "max_tokens",
    "refusal": "refusal",
    "pause_turn": "pause",
}


def _block_to_dict(block: Any) -> dict[str, Any]:
    if isinstance(block, dict):
        return block
    return block.model_dump(mode="json", by_alias=True, exclude_none=True)


def to_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert neutral messages to the Messages API shape.

    Consecutive tool results are merged into one user message, as the API expects.
    A breakpoint for prompt caching is set on the last block of the last message.
    """
    out: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "user":
            out.append({"role": "user", "content": [{"type": "text", "text": msg.content}]})
        elif msg.role == "assistant":
            if msg.raw_provider == "anthropic" and msg.raw is not None:
                content = [_block_to_dict(b) for b in msg.raw]
            else:
                content = []
                if msg.content:
                    content.append({"type": "text", "text": msg.content})
                for call in msg.tool_calls:
                    content.append(
                        {
                            "type": "tool_use",
                            "id": call.id,
                            "name": call.name,
                            "input": call.arguments,
                        }
                    )
            out.append({"role": "assistant", "content": content})
        else:  # tool result
            block = {
                "type": "tool_result",
                "tool_use_id": msg.tool_call_id,
                "content": msg.content,
                "is_error": msg.is_error,
            }
            prev = out[-1] if out else None
            if (
                prev
                and prev["role"] == "user"
                and prev["content"]
                and prev["content"][-1].get("type") == "tool_result"
            ):
                prev["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
    if out and out[-1]["role"] == "user" and out[-1]["content"]:
        last = dict(out[-1]["content"][-1])
        last["cache_control"] = {"type": "ephemeral"}
        out[-1] = {"role": "user", "content": [*out[-1]["content"][:-1], last]}
    return out


def to_anthropic_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools
    ]


def parse_anthropic_response(response: Any) -> LLMResponse:
    """Turn a Messages API response into an ``LLMResponse``."""
    texts: list[str] = []
    thoughts: list[str] = []
    calls: list[ToolCall] = []
    for block in response.content:
        kind = getattr(block, "type", None)
        if kind == "text":
            texts.append(block.text)
        elif kind == "thinking":
            if getattr(block, "thinking", ""):
                thoughts.append(block.thinking)
        elif kind == "tool_use":
            args = block.input
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"__invalid_json__": args}
            calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(args or {})))
    stop = _STOP_REASONS.get(response.stop_reason or "", "other")
    if calls and stop == "end_turn":
        stop = "tool_use"
    usage = getattr(response, "usage", None)
    # With prompt caching, input_tokens only counts the uncached tail; cached reads and
    # cache writes are reported separately. Add them so the figure is the real input size.
    input_tokens = sum(
        getattr(usage, key, 0) or 0
        for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    )
    return LLMResponse(
        text="\n\n".join(t for t in texts if t).strip(),
        tool_calls=calls,
        stop_reason=stop,
        thinking="\n\n".join(thoughts).strip(),
        raw=[_block_to_dict(b) for b in response.content],
        usage={
            "input_tokens": input_tokens,
            "output_tokens": getattr(usage, "output_tokens", 0) or 0,
        },
        model=getattr(response, "model", "") or "",
    )


class AnthropicProvider(LLMProvider):
    name = "anthropic"
    default_model = "claude-sonnet-5-5"

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        effort: str = "medium",
        refusal_fallback: str = "default",
        max_retries: int = 4,
    ) -> None:
        super().__init__(model)
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - dependency is installed by default
            raise LLMError("The 'anthropic' package is not installed.") from exc
        self._anthropic = anthropic
        # Without an explicit key the SDK resolves credentials from the environment.
        client_options: dict[str, Any] = {"max_retries": max_retries}
        if api_key:
            client_options["api_key"] = api_key
        self._client = anthropic.AsyncAnthropic(**client_options)
        self.effort = effort
        self.refusal_fallback = refusal_fallback.strip().lower()

    @classmethod
    def from_settings(cls, settings: Settings) -> AnthropicProvider:
        return cls(
            settings.llm_model or None,
            api_key=settings.anthropic_api_key or None,
            effort=settings.anthropic_effort,
            refusal_fallback=settings.anthropic_refusal_fallback,
            max_retries=settings.llm_max_retries,
        )

    def _request(
        self, system: str, messages: list[Message], tools: list[ToolSpec], max_tokens: int
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": to_anthropic_messages(messages),
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": self.effort},
        }
        if tools:
            request["tools"] = to_anthropic_tools(tools)
        return request

    async def complete(
        self, *, system: str, messages: list[Message], tools: list[ToolSpec], max_tokens: int
    ) -> LLMResponse:
        request = self._request(system, messages, tools, max_tokens)
        a = self._anthropic
        try:
            if self.refusal_fallback == "default":
                response = await self._client.beta.messages.create(
                    **request, betas=[FALLBACK_BETA], fallbacks="default"
                )
            else:
                response = await self._client.messages.create(**request)
        except a.AuthenticationError as exc:
            raise LLMError("Anthropic rejected the API key (check ANTHROPIC_API_KEY).") from exc
        except a.RateLimitError as exc:
            raise LLMError("Anthropic rate limit reached; try again shortly.") from exc
        except a.BadRequestError as exc:
            raise LLMError(f"Anthropic rejected the request: {exc.message}") from exc
        except a.APIStatusError as exc:
            raise LLMError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        except a.APIConnectionError as exc:
            raise LLMError(
                "Could not reach the Anthropic API, even after retrying. Check the network "
                "connection and ask again."
            ) from exc
        return parse_anthropic_response(response)

    async def stream(
        self, *, system: str, messages: list[Message], max_tokens: int
    ) -> AsyncIterator[str]:
        request = self._request(system, messages, [], max_tokens)
        try:
            async with self._client.messages.stream(**request) as stream:
                async for text in stream.text_stream:
                    yield text
        except self._anthropic.APIError as exc:
            raise LLMError(f"Anthropic streaming failed: {exc}") from exc
