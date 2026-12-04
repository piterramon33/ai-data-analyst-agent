"""The agent loop, driven by the fake provider and by small scripted providers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import aclosing
from pathlib import Path
from typing import Any

import pytest

from app.agent.loop import AgentEvent, run_agent
from app.agent.tools import default_registry
from app.config import Settings
from app.data.sources import DataSource
from app.llm.base import STEP_LIMIT_NOTE, LLMError, LLMProvider, LLMResponse, Message, ToolCall
from app.llm.fake_provider import FakeProvider
from app.safety.sandbox import SubprocessSandbox
from tests.conftest import make_settings


class ScriptedProvider(LLMProvider):
    """Returns canned responses in order and records what it was sent."""

    name = "scripted"
    default_model = "scripted-1"

    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        super().__init__(None)
        self.responses = list(responses)
        self.seen: list[list[Message]] = []

    async def complete(self, *, system, messages, tools, max_tokens) -> LLMResponse:
        self.seen.append(list(messages))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def call(name: str, args: dict[str, Any], call_id: str = "c1") -> LLMResponse:
    return LLMResponse(text="", tool_calls=[ToolCall(call_id, name, args)], stop_reason="tool_use")


def answer(text: str, stop: str = "end_turn") -> LLMResponse:
    return LLMResponse(text=text, tool_calls=[], stop_reason=stop)  # type: ignore[arg-type]


async def collect(events: AsyncIterator[AgentEvent]) -> list[dict[str, Any]]:
    return [e.to_dict() async for e in events]


def agent(
    provider: LLMProvider,
    source: DataSource,
    settings: Settings,
    sandbox: SubprocessSandbox,
    question: str = "What were total revenue and orders by month in 2025?",
    history: list[Message] | None = None,
) -> AsyncIterator[AgentEvent]:
    return run_agent(
        question=question,
        source=source,
        provider=provider,
        registry=default_registry(),
        settings=settings,
        sandbox=sandbox,
        history=history,
    )


async def test_fake_provider_answers_the_sample_question_end_to_end(
    sample: DataSource, settings: Settings, sandbox: SubprocessSandbox
) -> None:
    events = await collect(agent(FakeProvider(), sample, settings, sandbox))
    types = [e["type"] for e in events]
    assert types[0] == "start"
    assert types[-2:] == ["answer", "done"]
    tools = [e["name"] for e in events if e["type"] == "tool_call"]
    assert tools == ["list_tables", "describe_table", "run_sql", "make_chart"]
    assert all(e["ok"] for e in events if e["type"] == "tool_result")
    assert "thinking" in types
    done = events[-1]
    assert done["stop_reason"] == "end_turn"
    assert done["steps"] == 5
    assert done["artifacts"]["sql"] and done["artifacts"]["chart"]
    assert done["artifacts"]["table"]["row_count"] == 12  # one row per month of 2025
    assert "Offline demo" in done["answer"]


async def test_fake_provider_python_question_uses_the_sandbox(
    sample: DataSource, settings: Settings, sandbox: SubprocessSandbox
) -> None:
    events = await collect(
        agent(FakeProvider(), sample, settings, sandbox, "Show summary statistics with Python.")
    )
    tools = [e["name"] for e in events if e["type"] == "tool_call"]
    assert "run_python" in tools
    done = events[-1]
    assert done["stop_reason"] == "end_turn", done
    assert done["artifacts"]["python"]
    assert done["artifacts"]["chart"]["data"][0]["type"] == "histogram"
    # The Table tab shows the Python summary, not the raw rows behind the histogram.
    assert done["artifacts"]["table"]["columns"][0] != "revenue"
    assert done["artifacts"]["table"]["row_count"] < 20


async def test_step_limit_forces_a_final_answer(
    sample: DataSource, sandbox: SubprocessSandbox, tmp_path: Path
) -> None:
    capped = make_settings(tmp_path, agent_max_steps=2)
    history: list[Message] = []
    events = await collect(agent(FakeProvider(), sample, capped, sandbox, history=history))
    done = events[-1]
    assert done["stop_reason"] == "step_limit"
    assert done["steps"] == 3  # two tool steps, then one final call without tools
    assert "ran out of steps" in done["answer"]
    assert any(m.role == "user" and m.content == STEP_LIMIT_NOTE for m in history)


async def test_tool_calls_after_the_step_limit_are_not_run(
    sample: DataSource, sandbox: SubprocessSandbox, tmp_path: Path
) -> None:
    capped = make_settings(tmp_path, agent_max_steps=1)
    provider = ScriptedProvider(
        [call("list_tables", {}, "a"), call("run_sql", {"sql": "SELECT 1"}, "b")]
    )
    history: list[Message] = []
    events = await collect(agent(provider, sample, capped, sandbox, history=history))
    assert [e["name"] for e in events if e["type"] == "tool_call"] == ["list_tables"]
    assert events[-1]["stop_reason"] == "step_limit"
    # The unrun call still gets a result, so the history stays valid for the next turn.
    unrun = [m for m in history if m.role == "tool" and m.tool_call_id == "b"]
    assert unrun and unrun[0].is_error


async def test_tool_errors_go_back_to_the_model_and_it_recovers(
    sample: DataSource, settings: Settings, sandbox: SubprocessSandbox
) -> None:
    provider = ScriptedProvider(
        [
            call("run_sql", {"sql": "DROP TABLE orders"}, "bad"),
            call("run_sql", {"sql": "SELECT COUNT(*) AS n FROM orders"}, "good"),
            answer("There are 4,000 orders."),
        ]
    )
    events = await collect(agent(provider, sample, settings, sandbox))
    results = [e for e in events if e["type"] == "tool_result"]
    assert [r["ok"] for r in results] == [False, True]
    # The model saw the error message as a tool result before retrying.
    error_msg = provider.seen[1][-1]
    assert error_msg.role == "tool" and error_msg.is_error and "error" in error_msg.content
    done = events[-1]
    assert done["stop_reason"] == "end_turn"
    assert done["answer"] == "There are 4,000 orders."
    assert done["artifacts"]["table"]["rows"] == [[4000]]
    assert sample.execute("SELECT COUNT(*) FROM orders", limit=1, timeout=10).rows == [[4000]]


async def test_model_errors_end_the_turn_cleanly(
    sample: DataSource, settings: Settings, sandbox: SubprocessSandbox
) -> None:
    provider = ScriptedProvider([LLMError("Authentication failed: check ANTHROPIC_API_KEY.")])
    events = await collect(agent(provider, sample, settings, sandbox))
    assert [e["type"] for e in events][-2:] == ["error", "done"]
    assert events[-1]["stop_reason"] == "error"
    assert "ANTHROPIC_API_KEY" in events[-2]["message"]


async def test_refusal_closes_pending_tool_calls(
    sample: DataSource, settings: Settings, sandbox: SubprocessSandbox
) -> None:
    refusal = LLMResponse(
        text="", tool_calls=[ToolCall("x", "run_sql", {"sql": "SELECT 1"})], stop_reason="refusal"
    )
    history: list[Message] = []
    provider = ScriptedProvider([refusal])
    events = await collect(agent(provider, sample, settings, sandbox, history=history))
    assert events[-1]["stop_reason"] == "refusal"
    assert "declined" in events[-1]["answer"]
    assert not [e for e in events if e["type"] == "tool_call"]
    assert history[-1].role == "tool" and history[-1].tool_call_id == "x"


async def test_max_tokens_is_flagged(
    sample: DataSource, settings: Settings, sandbox: SubprocessSandbox
) -> None:
    provider = ScriptedProvider([answer("Partial answer", stop="max_tokens")])
    events = await collect(agent(provider, sample, settings, sandbox))
    assert events[-1]["stop_reason"] == "max_tokens"
    assert "cut off" in events[-1]["answer"]


async def test_interrupted_turn_leaves_a_valid_history(
    sample: DataSource, settings: Settings, sandbox: SubprocessSandbox
) -> None:
    history: list[Message] = []
    provider = ScriptedProvider([call("list_tables", {}, "pending")])
    async with aclosing(agent(provider, sample, settings, sandbox, history=history)) as stream:
        async for event in stream:
            if event.type == "tool_call":
                break  # the client went away before the tool ran
    assert history[-1].role == "tool"
    assert history[-1].tool_call_id == "pending"
    assert history[-1].is_error


async def test_follow_up_questions_share_history(
    sample: DataSource, settings: Settings, sandbox: SubprocessSandbox
) -> None:
    history: list[Message] = []
    provider = FakeProvider()
    first = await collect(agent(provider, sample, settings, sandbox, history=history))
    second = await collect(
        agent(
            provider,
            sample,
            settings,
            sandbox,
            "How does revenue split between sales channels?",
            history,
        )
    )
    assert first[-1]["stop_reason"] == second[-1]["stop_reason"] == "end_turn"
    assert [m.content for m in history if m.role == "user"] == [
        "What were total revenue and orders by month in 2025?",
        "How does revenue split between sales channels?",
    ]
    assert second[-1]["artifacts"]["chart"]["data"][0]["type"] == "pie"


@pytest.mark.parametrize(
    "question",
    [
        "Which 5 product categories generate the most revenue?",
        "Which countries have the highest average order value?",
    ],
)
async def test_other_example_questions(
    sample: DataSource, settings: Settings, sandbox: SubprocessSandbox, question: str
) -> None:
    events = await collect(agent(FakeProvider(), sample, settings, sandbox, question))
    done = events[-1]
    assert done["stop_reason"] == "end_turn"
    assert done["artifacts"]["table"]["row_count"] >= 5
    assert done["artifacts"]["chart"]
