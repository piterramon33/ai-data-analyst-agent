"""Google Gemini provider (google-genai SDK with function declarations).

The model's own ``Content`` is replayed unchanged on the next turn so that thought
signatures survive, which the newer Gemini models require for multi-step tool use.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from typing import Any

from app.config import Settings
from app.llm.base import LLMError, LLMProvider, LLMResponse, Message, StopReason, ToolCall, ToolSpec

_FINISH: dict[str, StopReason] = {
    "STOP": "end_turn",
    "MAX_TOKENS": "max_tokens",
    "SAFETY": "refusal",
    "PROHIBITED_CONTENT": "refusal",
    "BLOCKLIST": "refusal",
    "SPII": "refusal",
}


class GeminiProvider(LLMProvider):
    name = "gemini"
    default_model = "gemini-2.5-flash"

    def __init__(self, model: str | None = None, *, api_key: str | None = None) -> None:
        super().__init__(model)
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:  # pragma: no cover
            raise LLMError("The 'google-genai' package is not installed.") from exc
        self._types = types
        self._client = genai.Client(api_key=api_key) if api_key else genai.Client()

    @classmethod
    def from_settings(cls, settings: Settings) -> GeminiProvider:
        return cls(settings.llm_model or None, api_key=settings.gemini_api_key or None)

    def _contents(self, messages: list[Message]) -> list[Any]:
        types = self._types
        contents: list[Any] = []
        for msg in messages:
            if msg.role == "user":
                contents.append(
                    types.Content(role="user", parts=[types.Part.from_text(text=msg.content)])
                )
            elif msg.role == "assistant":
                if msg.raw_provider == "gemini" and msg.raw is not None:
                    contents.append(msg.raw)
                    continue
                parts = [types.Part.from_text(text=msg.content)] if msg.content else []
                parts += [
                    types.Part(
                        function_call=types.FunctionCall(id=c.id, name=c.name, args=c.arguments)
                    )
                    for c in msg.tool_calls
                ]
                contents.append(types.Content(role="model", parts=parts))
            else:
                part = types.Part(
                    function_response=types.FunctionResponse(
                        id=msg.tool_call_id,
                        name=msg.tool_name or "",
                        response={"error": msg.content}
                        if msg.is_error
                        else {"result": msg.content},
                    )
                )
                prev = contents[-1] if contents else None
                if (
                    prev is not None
                    and prev.role == "user"
                    and prev.parts
                    and prev.parts[-1].function_response
                ):
                    prev.parts.append(part)
                else:
                    contents.append(types.Content(role="user", parts=[part]))
        return contents

    def _config(self, system: str, tools: list[ToolSpec], max_tokens: int) -> Any:
        types = self._types
        config: dict[str, Any] = {"system_instruction": system, "max_output_tokens": max_tokens}
        if tools:
            config["tools"] = [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t.name,
                            description=t.description,
                            parameters_json_schema=t.parameters,
                        )
                        for t in tools
                    ]
                )
            ]
            config["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(
                disable=True
            )
        return types.GenerateContentConfig(**config)

    async def complete(
        self, *, system: str, messages: list[Message], tools: list[ToolSpec], max_tokens: int
    ) -> LLMResponse:
        try:
            response = await self._client.aio.models.generate_content(
                model=self.model,
                contents=self._contents(messages),
                config=self._config(system, tools, max_tokens),
            )
        except Exception as exc:  # the SDK raises several unrelated error types
            raise LLMError(f"Gemini API error: {exc}") from exc
        if not response.candidates:
            return LLMResponse(text="", tool_calls=[], stop_reason="refusal")
        candidate = response.candidates[0]
        content = candidate.content
        texts: list[str] = []
        thoughts: list[str] = []
        calls: list[ToolCall] = []
        for part in content.parts if content and content.parts else []:
            if part.function_call:
                fc = part.function_call
                call_id = fc.id or f"call_{uuid.uuid4().hex[:12]}"
                calls.append(
                    ToolCall(id=call_id, name=fc.name or "", arguments=dict(fc.args or {}))
                )
            elif part.text:
                (thoughts if part.thought else texts).append(part.text)
        finish = getattr(candidate.finish_reason, "name", str(candidate.finish_reason or ""))
        stop: StopReason = "tool_use" if calls else _FINISH.get(finish, "end_turn")
        usage = response.usage_metadata
        return LLMResponse(
            text="".join(texts).strip(),
            tool_calls=calls,
            stop_reason=stop,
            thinking="".join(thoughts).strip(),
            raw=content,
            usage={
                "input_tokens": getattr(usage, "prompt_token_count", 0) or 0,
                "output_tokens": getattr(usage, "candidates_token_count", 0) or 0,
            },
            model=self.model,
        )

    async def stream(
        self, *, system: str, messages: list[Message], max_tokens: int
    ) -> AsyncIterator[str]:
        try:
            stream = await self._client.aio.models.generate_content_stream(
                model=self.model,
                contents=self._contents(messages),
                config=self._config(system, [], max_tokens),
            )
            async for chunk in stream:
                if chunk.text:
                    yield chunk.text
        except Exception as exc:
            raise LLMError(f"Gemini streaming failed: {exc}") from exc
