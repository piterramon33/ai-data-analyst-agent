"""The tool-calling agent loop.

``run_agent`` drives one question to an answer and yields ``AgentEvent`` objects
as it goes (step, thinking, tool_call, tool_result, answer, done), which the API
streams to the browser over SSE. The loop is provider-neutral: it talks to the
model only through ``LLMProvider.complete``.

The conversation (a list of ``Message``) is only ever appended to, so providers
that check replayed history (Anthropic thinking blocks, Gemini thought
signatures) see it exactly as before.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from app.agent.prompts import build_system_prompt
from app.agent.tools import ToolContext, ToolRegistry
from app.config import Settings
from app.data.sources import DataSource
from app.llm.base import STEP_LIMIT_NOTE, LLMError, LLMProvider, Message
from app.safety.sandbox import PythonSandbox


@dataclass
class AgentEvent:
    type: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, **self.data}


@dataclass
class Artifacts:
    """Everything an answer produced, for the Answer/SQL/Python/Table/Chart tabs."""

    sql: list[str] = field(default_factory=list)
    python: list[str] = field(default_factory=list)
    stdout: str = ""
    table: dict[str, Any] | None = None
    chart: dict[str, Any] | None = None

    def add(self, artifacts: dict[str, Any]) -> None:
        sql = artifacts.get("sql")
        if sql and sql not in self.sql:
            self.sql.append(sql)
        code = artifacts.get("python")
        if code:
            self.python.append(code)
        if artifacts.get("stdout"):
            self.stdout = artifacts["stdout"]
        if artifacts.get("table") is not None:
            self.table = artifacts["table"]
        elif artifacts.get("chart_table") is not None and self.table is None:
            self.table = artifacts["chart_table"]
        if artifacts.get("chart") is not None:
            self.chart = artifacts["chart"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sql": self.sql,
            "python": self.python,
            "stdout": self.stdout,
            "table": self.table,
            "chart": self.chart,
        }


def _close_dangling_calls(messages: list[Message], reason: str) -> None:
    """Give every unanswered tool call of the last assistant turn a result, so the
    stored history stays valid for the next request."""
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].role == "assistant":
            answered = {m.tool_call_id for m in messages[idx + 1 :] if m.role == "tool"}
            for call in messages[idx].tool_calls:
                if call.id not in answered:
                    messages.append(_tool_message(call.id, call.name, reason, error=True))
            return


def _tool_message(call_id: str, name: str, content: str, *, error: bool) -> Message:
    return Message(
        role="tool", content=content, tool_call_id=call_id, tool_name=name, is_error=error
    )


async def run_agent(
    *,
    question: str,
    source: DataSource,
    provider: LLMProvider,
    registry: ToolRegistry,
    settings: Settings,
    sandbox: PythonSandbox,
    history: list[Message] | None = None,
) -> AsyncIterator[AgentEvent]:
    """Answer ``question``. ``history`` (if given) is extended in place with this turn."""
    messages = history if history is not None else []
    messages.append(Message(role="user", content=question))
    ctx = ToolContext(source=source, settings=settings, sandbox=sandbox)
    started = time.monotonic()
    artifacts = Artifacts()
    usage = {"input_tokens": 0, "output_tokens": 0}
    answer = ""
    stop_reason = "end_turn"
    step = 0
    final_call = False

    try:
        system = await asyncio.to_thread(build_system_prompt, source, settings)
        specs = registry.specs()
        yield AgentEvent(
            "start",
            {
                "question": question,
                **provider.describe(),
                "source": source.info(),
                "max_steps": settings.agent_max_steps,
            },
        )

        while True:
            if step >= settings.agent_max_steps and not final_call:
                final_call = True
                messages.append(Message(role="user", content=STEP_LIMIT_NOTE))
            step += 1
            yield AgentEvent("step", {"step": step, "final": final_call})
            try:
                response = await provider.complete(
                    system=system,
                    messages=messages,
                    tools=specs,
                    max_tokens=settings.llm_max_tokens,
                )
            except LLMError as exc:
                stop_reason = "error"
                yield AgentEvent("error", {"message": str(exc)})
                break
            except Exception as exc:  # unexpected SDK error: report, keep the server alive
                stop_reason = "error"
                yield AgentEvent(
                    "error", {"message": f"The model call failed: {type(exc).__name__}: {exc}"}
                )
                break

            for key in usage:
                usage[key] += int(response.usage.get(key, 0))
            messages.append(response.to_message(provider.name))
            if response.thinking:
                yield AgentEvent("thinking", {"step": step, "text": response.thinking})

            if response.stop_reason == "refusal":
                stop_reason = "refusal"
                _close_dangling_calls(messages, "Not run: the model declined to continue.")
                answer = response.text or (
                    "The model declined to answer this request. Try rephrasing the question."
                )
                break

            if response.tool_calls and not final_call:
                if response.text:
                    yield AgentEvent("message", {"step": step, "text": response.text})
                for call in response.tool_calls:
                    yield AgentEvent(
                        "tool_call",
                        {
                            "step": step,
                            "id": call.id,
                            "name": call.name,
                            "arguments": call.arguments,
                        },
                    )
                    output = await asyncio.to_thread(registry.call, call.name, call.arguments, ctx)
                    messages.append(
                        _tool_message(call.id, call.name, output.content, error=not output.ok)
                    )
                    artifacts.add(output.artifacts)
                    yield AgentEvent(
                        "tool_result",
                        {
                            "step": step,
                            "id": call.id,
                            "name": call.name,
                            "ok": output.ok,
                            "summary": output.summary,
                            "artifacts": output.artifacts,
                        },
                    )
                continue

            if response.tool_calls:  # tools requested after the step limit: don't run them
                _close_dangling_calls(messages, "Not run: the step limit was reached.")
            if response.stop_reason == "pause" and not final_call:
                continue
            answer = response.text
            if final_call:
                stop_reason = "step_limit"
            elif response.stop_reason == "max_tokens":
                stop_reason = "max_tokens"
                answer += "\n\n_(The answer was cut off at the output token limit.)_"
            if not answer:
                answer = "I couldn't produce an answer. Try rephrasing the question."
            break
    finally:
        # If the client disconnected mid-turn, keep the stored history valid.
        _close_dangling_calls(messages, "Not run: the request was interrupted.")

    if answer:
        yield AgentEvent("answer", {"text": answer})
    yield AgentEvent(
        "done",
        {
            "answer": answer,
            "artifacts": artifacts.to_dict(),
            "steps": step,
            "stop_reason": stop_reason,
            "usage": usage,
            "duration_ms": int((time.monotonic() - started) * 1000),
        },
    )
