"""REST and SSE endpoints."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse

from app import __version__
from app.agent.loop import run_agent
from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    ConfigOut,
    ConnectRequest,
    HealthOut,
    LimitsOut,
    SourceOut,
)
from app.data.manager import EXAMPLE_QUESTIONS, SourceNotFound, source_summary
from app.data.sources import DataSource, DataSourceError
from app.llm.registry import available_providers
from app.services import Services

router = APIRouter(prefix="/api")


def services(request: Request) -> Services:
    return request.app.state.services


def _source(svc: Services, source_id: str) -> DataSource:
    try:
        return svc.sources.get(source_id)
    except SourceNotFound as exc:
        raise HTTPException(404, f"Unknown data source {source_id!r}.") from exc
    except DataSourceError as exc:
        raise HTTPException(400, str(exc)) from exc


def _summary(source: DataSource) -> dict[str, Any]:
    try:
        return source_summary(source)
    except DataSourceError as exc:
        raise HTTPException(400, str(exc)) from exc


# --------------------------------------------------------------------------- meta


@router.get("/health", response_model=HealthOut, tags=["meta"])
def health() -> HealthOut:
    return HealthOut(version=__version__)


@router.get("/config", response_model=ConfigOut, tags=["meta"])
def config(request: Request) -> ConfigOut:
    """Active provider and model, demo mode, example questions and safety limits."""
    svc = services(request)
    s = svc.settings
    return ConfigOut(
        provider=svc.provider.name,
        model=svc.provider.model,
        demo_mode=svc.provider.name == "fake",
        notice=svc.provider_notice,
        providers=available_providers(),
        example_questions=EXAMPLE_QUESTIONS,
        limits=LimitsOut(
            max_steps=s.agent_max_steps,
            sql_row_limit=s.sql_row_limit,
            sql_timeout_seconds=s.sql_timeout_seconds,
            python_timeout_seconds=s.python_timeout_seconds,
            python_memory_mb=s.python_memory_mb,
            max_upload_mb=s.max_upload_mb,
            allow_database_urls=s.allow_database_urls,
        ),
    )


# --------------------------------------------------------------------------- sources


@router.get("/sources", response_model=list[SourceOut], tags=["sources"])
def list_sources(request: Request) -> list[dict[str, Any]]:
    """Open data sources with their schemas."""
    return [_summary(s) for s in services(request).sources.list()]


@router.post("/sources/sample", response_model=SourceOut, tags=["sources"])
def load_sample(request: Request) -> dict[str, Any]:
    """Load (or return) the bundled e-commerce sample dataset."""
    try:
        source = services(request).sources.load_sample()
    except DataSourceError as exc:
        raise HTTPException(500, str(exc)) from exc
    return _summary(source)


@router.post("/sources/upload", response_model=SourceOut, tags=["sources"])
def upload(request: Request, files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """Upload one or more CSV/TSV/XLSX files. Each file (or Excel sheet) becomes a table
    in a new DuckDB data source."""
    svc = services(request)
    limit = svc.settings.max_upload_mb * 1024 * 1024
    payload = []
    for item in files:
        content = item.file.read(limit + 1)
        payload.append((item.filename or "upload.csv", content))
    try:
        source = svc.sources.add_upload(payload)
    except DataSourceError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _summary(source)


@router.post("/sources/connect", response_model=SourceOut, tags=["sources"])
def connect(request: Request, body: ConnectRequest) -> dict[str, Any]:
    """Connect a SQLite file or a Postgres database by URL. Queries run read-only."""
    try:
        source = services(request).sources.connect_url(body.url, body.label)
    except DataSourceError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _summary(source)


@router.get("/sources/{source_id}", response_model=SourceOut, tags=["sources"])
def get_source(request: Request, source_id: str) -> dict[str, Any]:
    """One data source with its tables and columns."""
    return _summary(_source(services(request), source_id))


@router.delete("/sources/{source_id}", status_code=204, tags=["sources"])
def delete_source(request: Request, source_id: str) -> None:
    svc = services(request)
    try:
        svc.sources.remove(source_id)
    except SourceNotFound as exc:
        raise HTTPException(404, f"Unknown data source {source_id!r}.") from exc
    svc.conversations.drop_source(source_id)


# --------------------------------------------------------------------------- chat


async def _agent_events(svc: Services, body: ChatRequest) -> AsyncIterator[dict[str, Any]]:
    source = _source(svc, body.source_id)
    conv = svc.conversations.get_or_create(body.conversation_id, source.id, svc.provider.name)
    if conv.lock.locked():
        raise HTTPException(409, "This conversation is already answering a question.")
    async with conv.lock:
        yield {"type": "conversation", "conversation_id": conv.id}
        agent = run_agent(
            question=body.question,
            source=source,
            provider=svc.provider,
            registry=svc.registry,
            settings=svc.settings,
            sandbox=svc.sandbox,
            history=conv.messages,
        )
        async with aclosing(agent) as stream:
            async for event in stream:
                yield event.to_dict()


@router.post("/chat", response_model=ChatResponse, tags=["chat"])
async def chat(request: Request, body: ChatRequest) -> dict[str, Any]:
    """Ask a question and wait for the complete answer (all events included)."""
    svc = services(request)
    async with aclosing(_agent_events(svc, body)) as stream:
        events = [event async for event in stream]
    done = next(e for e in reversed(events) if e["type"] == "done")
    return {
        "conversation_id": events[0]["conversation_id"],
        "answer": done["answer"],
        "artifacts": done["artifacts"],
        "steps": done["steps"],
        "stop_reason": done["stop_reason"],
        "usage": done["usage"],
        "duration_ms": done["duration_ms"],
        "events": events,
    }


SSE_DESCRIPTION = """\
Server-Sent Events stream (POST, so read it with `fetch`, not `EventSource`).
Each frame is `event: <type>` and `data: <json>`. Event types, in order:
`conversation` (conversation_id), `start` (provider, model, source), then per step
`step`, `thinking`, `message`, `tool_call` (name, arguments), `tool_result`
(ok, summary, artifacts), and finally `answer` (text) and `done` (answer,
artifacts, steps, stop_reason, usage). `error` reports a failed model call.
"""


@router.post(
    "/chat/stream",
    tags=["chat"],
    response_class=StreamingResponse,
    description=SSE_DESCRIPTION,
    responses={200: {"content": {"text/event-stream": {}}, "description": "Agent event stream"}},
)
async def chat_stream(request: Request, body: ChatRequest) -> StreamingResponse:
    """Ask a question and stream the agent's steps as they happen."""
    svc = services(request)
    _source(svc, body.source_id)  # fail fast with a normal HTTP error

    async def frames() -> AsyncIterator[str]:
        try:
            async with aclosing(_agent_events(svc, body)) as stream:
                async for event in stream:
                    if await request.is_disconnected():
                        break
                    payload = json.dumps(event, default=str)
                    yield f"event: {event['type']}\ndata: {payload}\n\n"
        except HTTPException as exc:
            payload = json.dumps({"type": "error", "message": exc.detail})
            yield f"event: error\ndata: {payload}\n\n"

    return StreamingResponse(
        frames(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
