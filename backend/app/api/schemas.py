"""Request and response models (they also document the OpenAPI schema)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ColumnOut(BaseModel):
    name: str
    type: str


class TableOut(BaseModel):
    name: str
    row_count: int | None = None
    columns: list[ColumnOut]


class SourceOut(BaseModel):
    id: str = Field(examples=["sample"])
    kind: str = Field(description="duckdb, sqlite or postgres", examples=["duckdb"])
    label: str
    dialect: str
    url: str | None = Field(default=None, description="Database URL with the password masked.")
    tables: list[TableOut] = []


class ConnectRequest(BaseModel):
    url: str = Field(
        description="sqlite:///path/to/file.db or postgresql://user:password@host:5432/dbname",
        examples=["sqlite:///data/shop.db"],
    )
    label: str | None = None


class ChatRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=4000,
        examples=["Which 5 product categories generate the most revenue?"],
    )
    source_id: str = Field(default="sample", description="Data source to query.")
    conversation_id: str | None = Field(
        default=None, description="Continue an earlier conversation (follow-up questions)."
    )


class TableData(BaseModel):
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool = False


class ArtifactsOut(BaseModel):
    sql: list[str] = Field(default=[], description="SQL queries run for this answer, in order.")
    python: list[str] = Field(default=[], description="Python code run for this answer.")
    stdout: str = ""
    table: TableData | None = Field(default=None, description="The last result table.")
    chart: dict[str, Any] | None = Field(default=None, description="Plotly figure JSON.")


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    artifacts: ArtifactsOut
    steps: int
    stop_reason: str = Field(description="end_turn, step_limit, max_tokens, refusal or error")
    usage: dict[str, int]
    duration_ms: int
    events: list[dict[str, Any]] = Field(description="Every agent event, as streamed over SSE.")


class LimitsOut(BaseModel):
    max_steps: int
    sql_row_limit: int
    sql_timeout_seconds: float
    python_timeout_seconds: float
    python_memory_mb: int
    max_upload_mb: int
    allow_database_urls: bool


class ConfigOut(BaseModel):
    provider: str
    model: str
    demo_mode: bool = Field(description="True when the offline fake provider is answering.")
    notice: str | None = None
    providers: list[str]
    example_questions: list[str]
    limits: LimitsOut


class HealthOut(BaseModel):
    status: str = "ok"
    version: str
