"""Agent tools and the tool registry.

Each tool declares a Pydantic input model (its JSON Schema is sent to the model,
and every call is validated against it before it runs) and returns a
``ToolOutput``: compact JSON text for the model plus richer artifacts for the UI
(SQL, Python code, result tables, Plotly figures).

``ToolRegistry`` is the extension point for more tools: register an instance of a
``Tool`` subclass and the agent offers it to the model.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.config import Settings
from app.data.sources import DataSource, DataSourceError, QueryResult
from app.llm.base import ToolSpec
from app.safety.sandbox import PythonSandbox
from app.safety.sql_guard import SQLGuardError, validate_select

# How many rows of a result the model sees (the UI gets up to the row limit).
LLM_PREVIEW_ROWS = 30
MAX_CELL_CHARS = 200


@dataclass
class ToolContext:
    source: DataSource
    settings: Settings
    sandbox: PythonSandbox


@dataclass
class ToolOutput:
    ok: bool
    content: str  # what the model sees (JSON text)
    summary: str  # one line for the UI timeline
    artifacts: dict[str, Any] = field(default_factory=dict)


class ToolError(Exception):
    """A tool failed in a way the model can recover from (bad SQL, unknown table...)."""


class Tool(ABC):
    name: ClassVar[str]
    description: ClassVar[str]
    input_model: ClassVar[type[BaseModel]]

    def spec(self) -> ToolSpec:
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        return ToolSpec(name=self.name, description=self.description, parameters=schema)

    def __call__(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolOutput:
        try:
            args = self.input_model.model_validate(arguments)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'input'}: {e['msg']}" for e in exc.errors()
            )
            return _error(f"Invalid arguments for {self.name}: {problems}")
        try:
            return self.run(args, ctx)
        except (ToolError, SQLGuardError, DataSourceError) as exc:
            return _error(str(exc))

    @abstractmethod
    def run(self, args: Any, ctx: ToolContext) -> ToolOutput: ...


def _error(message: str) -> ToolOutput:
    return ToolOutput(
        ok=False, content=json.dumps({"error": message}), summary=message[:200], artifacts={}
    )


def _clip(value: Any) -> Any:
    if isinstance(value, str) and len(value) > MAX_CELL_CHARS:
        return value[:MAX_CELL_CHARS] + "..."
    return value


def table_artifact(result: QueryResult) -> dict[str, Any]:
    return {
        "columns": result.columns,
        "rows": result.rows,
        "row_count": result.row_count,
        "truncated": result.truncated,
    }


def result_for_llm(result: QueryResult, limit: int) -> dict[str, Any]:
    preview = [[_clip(v) for v in row] for row in result.rows[:LLM_PREVIEW_ROWS]]
    data: dict[str, Any] = {
        "columns": result.columns,
        "rows": preview,
        "row_count": result.row_count,
        "truncated_at_row_limit": result.truncated,
    }
    if result.row_count > LLM_PREVIEW_ROWS:
        data["note"] = f"Showing the first {LLM_PREVIEW_ROWS} of {result.row_count} rows."
    if result.truncated:
        data["note"] = (
            f"The result was cut at the row limit of {limit}; "
            "aggregate in SQL for complete numbers."
        )
    return data


def run_guarded_query(
    ctx: ToolContext, sql: str, limit: int | None = None
) -> tuple[str, QueryResult]:
    clean = validate_select(sql, ctx.source.dialect)
    row_limit = limit or ctx.settings.sql_row_limit
    result = ctx.source.execute(clean, limit=row_limit, timeout=ctx.settings.sql_timeout_seconds)
    return clean, result


# --------------------------------------------------------------------------- tools


class _NoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ListTables(Tool):
    name = "list_tables"
    description = "List the tables in the connected data source with row and column counts."
    input_model = _NoArgs

    def run(self, args: _NoArgs, ctx: ToolContext) -> ToolOutput:
        tables = ctx.source.tables()
        data = {
            "dialect": ctx.source.dialect,
            "tables": [
                {"name": t.name, "rows": t.row_count, "columns": len(t.columns)} for t in tables
            ],
        }
        return ToolOutput(
            ok=True,
            content=json.dumps(data),
            summary=f"{len(tables)} table(s): {', '.join(t.name for t in tables)[:150]}",
        )


class DescribeTableArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    table: str = Field(description="Table name exactly as returned by list_tables.")
    sample_rows: int = Field(default=5, ge=0, le=20, description="How many sample rows to show.")


class DescribeTable(Tool):
    name = "describe_table"
    description = "Show a table's columns with their types, its row count and a few sample rows."
    input_model = DescribeTableArgs

    def run(self, args: DescribeTableArgs, ctx: ToolContext) -> ToolOutput:
        info = ctx.source.describe_table(args.table, args.sample_rows)
        info["sample_rows"]["rows"] = [[_clip(v) for v in r] for r in info["sample_rows"]["rows"]]
        return ToolOutput(
            ok=True,
            content=json.dumps(info),
            summary=f"{info['table']}: {len(info['columns'])} columns, {info['row_count']} rows",
        )


class RunSQLArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sql: str = Field(description="One read-only SELECT query (WITH clauses allowed).")


class RunSQL(Tool):
    name = "run_sql"
    description = (
        "Run one read-only SELECT query against the data source and return the result. "
        "Only SELECT/WITH queries are accepted; writes, DDL and file access are rejected. "
        "Results are capped at a row limit, so aggregate in SQL rather than fetching raw rows."
    )
    input_model = RunSQLArgs

    def run(self, args: RunSQLArgs, ctx: ToolContext) -> ToolOutput:
        sql, result = run_guarded_query(ctx, args.sql)
        return ToolOutput(
            ok=True,
            content=json.dumps(result_for_llm(result, ctx.settings.sql_row_limit)),
            summary=(
                f"{result.row_count} row(s)"
                f"{' (truncated)' if result.truncated else ''} in {result.duration_ms} ms"
            ),
            artifacts={"sql": sql, "table": table_artifact(result)},
        )


class RunPythonArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str = Field(
        description=(
            "Python code to run. pandas is available as pd and numpy as np. If input_sql is "
            "given, its result is loaded as the DataFrame df. Print what you want to see, and "
            "assign a DataFrame, Series or value to `result` to return it as a table."
        )
    )
    input_sql: str | None = Field(
        default=None,
        description="Optional read-only SELECT whose result is passed to the code as df.",
    )


class RunPython(Tool):
    name = "run_python"
    description = (
        "Run a short Python (pandas/numpy) analysis in a sandboxed subprocess with a timeout "
        "and no network or file access outside its temp directory. Use it for statistics, "
        "reshaping or calculations that are awkward in SQL. Load data with input_sql."
    )
    input_model = RunPythonArgs

    def run(self, args: RunPythonArgs, ctx: ToolContext) -> ToolOutput:
        inputs = {}
        artifacts: dict[str, Any] = {"python": args.code}
        if args.input_sql:
            sql, data = run_guarded_query(ctx, args.input_sql, ctx.settings.python_input_row_limit)
            inputs["df"] = data.to_frame()
            artifacts["sql"] = sql
        outcome = ctx.sandbox.run(args.code, inputs)
        artifacts["stdout"] = outcome.stdout
        if outcome.result and "columns" in outcome.result:
            artifacts["table"] = outcome.result
        payload: dict[str, Any] = {"stdout": outcome.stdout[-6000:]}
        if outcome.result:
            result = dict(outcome.result)
            if "rows" in result:
                result["rows"] = result["rows"][:LLM_PREVIEW_ROWS]
            payload["result"] = result
        if not outcome.ok:
            payload["error"] = outcome.error
            payload["stderr"] = outcome.stderr[-3000:]
            artifacts["stderr"] = outcome.stderr
            return ToolOutput(
                ok=False,
                content=json.dumps(payload),
                summary=outcome.error[:200],
                artifacts=artifacts,
            )
        return ToolOutput(
            ok=True,
            content=json.dumps(payload, default=str),
            summary=f"Python ran in {outcome.duration_ms} ms",
            artifacts=artifacts,
        )


ChartType = Literal["bar", "line", "area", "scatter", "pie", "histogram", "box"]

# Series colours, matched to the UI. plotly.express writes them into each trace.
CHART_COLORS = ["#1d4e89", "#d08c1f", "#2f6b55", "#a2463a", "#6a5a9e", "#3f8fa3", "#7d8b3a"]
# Charts may plot more rows than a query returns (a histogram of every order), but the
# figure goes to the browser as JSON, so it stays bounded.
CHART_ROW_LIMIT = 10_000


class MakeChartArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sql: str = Field(description="Read-only SELECT that returns the data to plot.")
    chart_type: ChartType = Field(description="Kind of chart.")
    x: str = Field(description="Column for the x axis (for pie: the category labels).")
    y: str | None = Field(
        default=None,
        description="Column for the y axis (for pie: the values). Optional for histogram.",
    )
    color: str | None = Field(default=None, description="Optional column to split series by.")
    title: str = Field(default="", description="Chart title.")


class MakeChart(Tool):
    name = "make_chart"
    description = (
        "Draw a Plotly chart from the result of a read-only SELECT query. Keep the result "
        "small and aggregated (for example one row per category or per month)."
    )
    input_model = MakeChartArgs

    def run(self, args: MakeChartArgs, ctx: ToolContext) -> ToolOutput:
        import plotly.express as px
        from pandas.api.types import is_string_dtype

        sql, result = run_guarded_query(
            ctx, args.sql, max(ctx.settings.sql_row_limit, CHART_ROW_LIMIT)
        )
        frame = result.to_frame()
        needed = [c for c in (args.x, args.y, args.color) if c]
        missing = [c for c in needed if c not in frame.columns]
        if missing:
            raise ToolError(
                f"Column(s) {', '.join(missing)} not in the query result. "
                f"Available: {', '.join(frame.columns)}."
            )
        if args.chart_type not in {"histogram", "box"} and not args.y:
            raise ToolError(f"A {args.chart_type} chart needs a y column.")
        kwargs: dict[str, Any] = {
            "title": args.title or None,
            "color_discrete_sequence": CHART_COLORS,
        }
        if args.color:
            kwargs["color"] = args.color
        kind = args.chart_type
        if kind == "pie":
            fig = px.pie(frame, names=args.x, values=args.y, **kwargs)
        elif kind == "histogram":
            fig = px.histogram(frame, x=args.x, y=args.y, **kwargs)
        elif kind == "box":
            fig = px.box(frame, x=args.x if args.y else None, y=args.y or args.x, **kwargs)
        else:
            plot = {"bar": px.bar, "line": px.line, "area": px.area, "scatter": px.scatter}[kind]
            if kind == "line":
                kwargs["markers"] = True
            fig = plot(frame, x=args.x, y=args.y, **kwargs)
            if is_string_dtype(frame[args.x]):
                # Text such as "2025-01" would otherwise be read as dates by Plotly and
                # get day-level ticks; keep the values exactly as the query returned them.
                fig.update_xaxes(type="category")
        fig.update_layout(template="plotly_white", margin={"l": 40, "r": 20, "t": 60, "b": 40})
        figure = json.loads(fig.to_json())
        figure["layout"].pop("template", None)  # the UI applies its own theme
        cut = " (cut at the chart row limit)" if result.truncated else ""
        return ToolOutput(
            ok=True,
            content=json.dumps(
                {
                    "chart": f"{kind} chart created from {result.row_count} rows{cut}",
                    "columns": needed,
                }
            ),
            summary=f"{kind} chart from {result.row_count:,} rows{cut}",
            # The chart's data fills the Table tab only if no query or Python result did.
            artifacts={"sql": sql, "chart": figure, "chart_table": table_artifact(result)},
        )


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs(self) -> list[ToolSpec]:
        return [t.spec() for t in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def call(self, name: str, arguments: dict[str, Any], ctx: ToolContext) -> ToolOutput:
        tool = self.get(name)
        if tool is None:
            return _error(f"Unknown tool {name!r}. Available tools: {', '.join(self.names())}.")
        try:
            return tool(arguments, ctx)
        except Exception as exc:  # last line of defence: report, don't crash the loop
            return _error(f"{name} failed unexpectedly: {type(exc).__name__}: {exc}")


def default_registry() -> ToolRegistry:
    return ToolRegistry([ListTables(), DescribeTable(), RunSQL(), RunPython(), MakeChart()])
