"""OpenAI provider (Chat Completions with function tools)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from app.config import Settings
from app.llm.base import LLMError, LLMProvider, LLMResponse, Message, StopReason, ToolCall, ToolSpec

_FINISH: dict[str, StopReason] = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}


def to_openai_messages(system: str, messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for msg in messages:
        if msg.role == "user":
            out.append({"role": "user", "content": msg.content})
        elif msg.role == "assistant":
            item: dict[str, Any] = {"role": "assistant", "content": msg.content or None}
            if msg.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                    }
                    for c in msg.tool_calls
                ]
            out.append(item)
        else:
            out.append({"role": "tool", "tool_call_id": msg.tool_call_id, "content": msg.content})
    return out


def to_openai_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
        }
        for t in tools
    ]


def parse_openai_response(response: Any) -> LLMResponse:
    choice = response.choices[0]
    message = choice.message
    calls: list[ToolCall] = []
    for tc in message.tool_calls or []:
        try:
            args = json.loads(tc.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {"__invalid_json__": tc.function.arguments}
        calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
    stop = _FINISH.get(choice.finish_reason or "", "other")
    if calls:
        stop = "tool_use"
    usage = getattr(response, "usage", None)
    return LLMResponse(
        text=(message.content or "").strip(),
        tool_calls=calls,
        stop_reason=stop,
        usage={
            "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
        },
        model=getattr(response, "model", "") or "",
    )


class OpenAIProvider(LLMProvider):
    name = "openai"
    default_model = "gpt-5"

    def __init__(
        self, model: str | None = None, *, api_key: str | None = None, max_retries: int = 4
    ) -> None:
        super().__init__(model)
        try:
            import openai
        except ImportError as exc:  # pragma: no cover
            raise LLMError("The 'openai' package is not installed.") from exc
        self._openai = openai
        client_options: dict[str, Any] = {"max_retries": max_retries}
        if api_key:
            client_options["api_key"] = api_key
        self._client = openai.AsyncOpenAI(**client_options)

    @classmethod
    def from_settings(cls, settings: Settings) -> OpenAIProvider:
        return cls(
            settings.llm_model or None,
            api_key=settings.openai_api_key or None,
            max_retries=settings.llm_max_retries,
        )

    async def complete(
        self, *, system: str, messages: list[Message], tools: list[ToolSpec], max_tokens: int
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": to_openai_messages(system, messages),
            "max_completion_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = to_openai_tools(tools)
        try:
            response = await self._client.chat.completions.create(**kwargs)
        except self._openai.APIError as exc:
            raise LLMError(f"OpenAI API error: {exc}") from exc
        return parse_openai_response(response)

    async def stream(
        self, *, system: str, messages: list[Message], max_tokens: int
    ) -> AsyncIterator[str]:
        try:
            stream = await self._client.chat.completions.create(
                model=self.model,
                messages=to_openai_messages(system, messages),
                max_completion_tokens=max_tokens,
                stream=True,
            )
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except self._openai.APIError as exc:
            raise LLMError(f"OpenAI streaming failed: {exc}") from exc
