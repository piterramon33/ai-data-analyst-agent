"""Ollama provider (local models through the /api/chat endpoint)."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.config import Settings
from app.llm.base import LLMError, LLMProvider, LLMResponse, Message, ToolCall, ToolSpec


def to_ollama_messages(system: str, messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for msg in messages:
        if msg.role == "user":
            out.append({"role": "user", "content": msg.content})
        elif msg.role == "assistant":
            item: dict[str, Any] = {"role": "assistant", "content": msg.content}
            if msg.tool_calls:
                item["tool_calls"] = [
                    {"function": {"name": c.name, "arguments": c.arguments}} for c in msg.tool_calls
                ]
            out.append(item)
        else:
            out.append({"role": "tool", "content": msg.content, "tool_name": msg.tool_name or ""})
    return out


def parse_ollama_response(data: dict[str, Any]) -> LLMResponse:
    message = data.get("message") or {}
    calls: list[ToolCall] = []
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"__invalid_json__": args}
        calls.append(
            ToolCall(id=f"call_{uuid.uuid4().hex[:12]}", name=fn.get("name", ""), arguments=args)
        )
    done_reason = data.get("done_reason")
    stop = "tool_use" if calls else ("max_tokens" if done_reason == "length" else "end_turn")
    return LLMResponse(
        text=(message.get("content") or "").strip(),
        tool_calls=calls,
        stop_reason=stop,
        thinking=(message.get("thinking") or "").strip(),
        usage={
            "input_tokens": int(data.get("prompt_eval_count") or 0),
            "output_tokens": int(data.get("eval_count") or 0),
        },
        model=data.get("model", ""),
    )


class OllamaProvider(LLMProvider):
    name = "ollama"
    default_model = "qwen3"

    def __init__(
        self, model: str | None = None, *, base_url: str = "http://localhost:11434"
    ) -> None:
        super().__init__(model)
        self.base_url = base_url.rstrip("/")

    @classmethod
    def from_settings(cls, settings: Settings) -> OllamaProvider:
        return cls(settings.llm_model or None, base_url=settings.ollama_base_url)

    async def complete(
        self, *, system: str, messages: list[Message], tools: list[ToolSpec], max_tokens: int
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": to_ollama_messages(system, messages),
            "stream": False,
            "options": {"num_predict": max_tokens},
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        try:
            async with httpx.AsyncClient(timeout=300) as client:
                response = await client.post(f"{self.base_url}/api/chat", json=payload)
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama request failed ({self.base_url}): {exc}") from exc
        return parse_ollama_response(response.json())

    async def stream(
        self, *, system: str, messages: list[Message], max_tokens: int
    ) -> AsyncIterator[str]:
        payload = {
            "model": self.model,
            "messages": to_ollama_messages(system, messages),
            "stream": True,
            "options": {"num_predict": max_tokens},
        }
        try:
            async with (
                httpx.AsyncClient(timeout=300) as client,
                client.stream("POST", f"{self.base_url}/api/chat", json=payload) as response,
            ):
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    text = (chunk.get("message") or {}).get("content")
                    if text:
                        yield text
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama streaming failed: {exc}") from exc
