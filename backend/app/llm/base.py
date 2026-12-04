"""Provider-neutral types for chat with tool calling.

Every provider adapter converts these types to and from its own wire format. An
assistant message also keeps the provider's raw content (``raw``) so it can be
replayed unchanged on the next request: Anthropic requires thinking blocks to be
passed back exactly as received, and Gemini needs its thought signatures.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["user", "assistant", "tool"]
StopReason = Literal["end_turn", "tool_use", "max_tokens", "refusal", "pause", "other"]

# Sent as a user message when the agent runs out of steps, asking for a final answer.
STEP_LIMIT_NOTE = (
    "Step limit reached. Do not call any more tools. Answer the question now with what "
    "you have found so far, and say briefly what is still uncertain."
)


@dataclass(frozen=True)
class ToolSpec:
    """A tool the model may call: a name, a description and a JSON Schema for its input."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    # For role == "tool": which call this answers, and whether the tool failed.
    tool_call_id: str | None = None
    tool_name: str | None = None
    is_error: bool = False
    # Provider-native assistant content, replayed verbatim to the same provider.
    raw: Any = None
    raw_provider: str | None = None


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: StopReason
    thinking: str = ""
    raw: Any = None
    usage: dict[str, int] = field(default_factory=dict)
    model: str = ""

    def to_message(self, provider: str) -> Message:
        return Message(
            role="assistant",
            content=self.text,
            tool_calls=list(self.tool_calls),
            raw=self.raw,
            raw_provider=provider,
        )


class LLMError(RuntimeError):
    """A provider call failed (bad key, network, rate limit, invalid request...)."""


class LLMProvider(ABC):
    """Interface every provider implements."""

    name: str = "base"
    default_model: str = ""

    def __init__(self, model: str | None = None) -> None:
        self.model = model or self.default_model

    @abstractmethod
    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
        max_tokens: int,
    ) -> LLMResponse:
        """One model turn. May return text, tool calls, or both."""

    async def stream(
        self,
        *,
        system: str,
        messages: list[Message],
        max_tokens: int,
    ) -> AsyncIterator[str]:
        """Stream a plain-text reply (no tools). Providers override this for token streaming;
        the default runs ``complete`` and yields the whole text at once."""
        response = await self.complete(
            system=system, messages=messages, tools=[], max_tokens=max_tokens
        )
        if response.text:
            yield response.text

    def describe(self) -> dict[str, str]:
        return {"provider": self.name, "model": self.model}
