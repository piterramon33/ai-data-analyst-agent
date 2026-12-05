"""Each agent tool, called the way the agent loop calls it."""

from __future__ import annotations

import json

import pytest

from app.agent.tools import ToolContext, ToolRegistry, default_registry
from app.config import Settings
from app.data.sources import DataSource
from app.safety.sandbox import SubprocessSandbox


@pytest.fixture(scope="module")
def ctx(sample: DataSource, settings: Settings, sandbox: SubprocessSandbox) -> ToolContext:
    return ToolContext(source=sample, settings=settings, sandbox=sandbox)


@pytest.fixture(scope="module")
def registry() -> ToolRegistry:
    return default_registry()


def test_registry_exposes_the_five_tools_with_json_schemas(registry: ToolRegistry) -> None:
    assert registry.names() == [
        "list_tables",
        "describe_table",
        "run_sql",
        "run_python",
        "make_chart",
    ]
    for spec in registry.specs():
        assert spec.description
        assert spec.parameters["type"] == "object"
        assert spec.parameters.get("additionalProperties") is False


def test_list_tables(registry: ToolRegistry, ctx: ToolContext) -> None:
    out = registry.call("list_tables", {}, ctx)
    assert out.ok
    tables = {t["name"]: t for t in json.loads(out.content)["tables"]}
    assert set(tables) == {"customers", "orders", "products"}
    assert tables["orders"]["rows"] == 4000


def test_describe_table(registry: ToolRegistry, ctx: ToolContext) -> None:
    out = registry.call("describe_table", {"table": "orders", "sample_rows": 3}, ctx)
    assert out.ok
    data = json.loads(out.content)
    names = [c["name"] for c in data["columns"]]
    assert {"order_id", "order_date", "revenue", "channel"} <= set(names)
    assert len(data["sample_rows"]["rows"]) == 3


def test_describe_unknown_table_is_a_recoverable_error(
    registry: ToolRegistry, ctx: ToolContext
) -> None:
    out = registry.call("describe_table", {"table": "nope"}, ctx)
    assert out.ok is False
    assert "nope" in json.loads(out.content)["error"]


def test_run_sql(registry: ToolRegistry, ctx: ToolContext) -> None:
    sql = "SELECT channel, ROUND(SUM(revenue), 2) AS revenue FROM orders GROUP BY 1 ORDER BY 2 DESC"
    out = registry.call("run_sql", {"sql": sql}, ctx)
    assert out.ok, out.content
    assert out.artifacts["sql"] == sql
    table = out.artifacts["table"]
    assert table["columns"] == ["channel", "revenue"]
    assert table["row_count"] >= 2
    assert json.loads(out.content)["rows"] == table["rows"]


def test_run_sql_rejects_writes(registry: ToolRegistry, ctx: ToolContext) -> None:
    out = registry.call("run_sql", {"sql": "DELETE FROM orders"}, ctx)
    assert out.ok is False
    assert "error" in json.loads(out.content)
    assert out.artifacts == {}


def test_run_sql_reports_sql_errors(registry: ToolRegistry, ctx: ToolContext) -> None:
    out = registry.call("run_sql", {"sql": "SELECT no_such_column FROM orders"}, ctx)
    assert out.ok is False


def test_run_sql_respects_row_limit(sample: DataSource, sandbox: SubprocessSandbox, tmp_path):
    from tests.conftest import make_settings

    small = ToolContext(sample, make_settings(tmp_path, sql_row_limit=10), sandbox)
    out = default_registry().call("run_sql", {"sql": "SELECT * FROM orders"}, small)
    assert out.ok
    assert out.artifacts["table"]["row_count"] == 10
    assert out.artifacts["table"]["truncated"] is True
    assert "row limit of 10" in json.loads(out.content)["note"]


def test_invalid_arguments_are_reported(registry: ToolRegistry, ctx: ToolContext) -> None:
    out = registry.call("run_sql", {"query": "SELECT 1"}, ctx)
    assert out.ok is False
    assert "Invalid arguments for run_sql" in json.loads(out.content)["error"]


def test_unknown_tool(registry: ToolRegistry, ctx: ToolContext) -> None:
    out = registry.call("drop_everything", {}, ctx)
    assert out.ok is False
    assert "drop_everything" in out.content


def test_run_python_with_input_sql(registry: ToolRegistry, ctx: ToolContext) -> None:
    out = registry.call(
        "run_python",
        {
            "code": "print(len(df))\nresult = df.groupby('channel')['revenue'].sum().round(2)",
            "input_sql": "SELECT channel, revenue FROM orders",
        },
        ctx,
    )
    assert out.ok, out.content
    assert out.artifacts["stdout"].strip() == "4000"
    assert out.artifacts["sql"] == "SELECT channel, revenue FROM orders"
    assert out.artifacts["table"]["columns"] == ["channel", "revenue"]


def test_run_python_error_is_returned_to_the_model(
    registry: ToolRegistry, ctx: ToolContext
) -> None:
    out = registry.call("run_python", {"code": "1 / 0"}, ctx)
    assert out.ok is False
    assert json.loads(out.content)["error"] == "ZeroDivisionError: division by zero"


def test_run_python_input_sql_goes_through_the_guard(
    registry: ToolRegistry, ctx: ToolContext
) -> None:
    out = registry.call("run_python", {"code": "print(1)", "input_sql": "DROP TABLE orders"}, ctx)
    assert out.ok is False


@pytest.mark.parametrize(
    ("chart_type", "x", "y"),
    [("bar", "channel", "revenue"), ("line", "channel", "revenue"), ("pie", "channel", "revenue")],
)
def test_make_chart(
    registry: ToolRegistry, ctx: ToolContext, chart_type: str, x: str, y: str
) -> None:
    sql = "SELECT channel, SUM(revenue) AS revenue FROM orders GROUP BY 1"
    out = registry.call(
        "make_chart",
        {"sql": sql, "chart_type": chart_type, "x": x, "y": y, "title": "Revenue"},
        ctx,
    )
    assert out.ok, out.content
    figure = out.artifacts["chart"]
    assert figure["data"][0]["type"] == {"bar": "bar", "line": "scatter", "pie": "pie"}[chart_type]
    assert figure["layout"]["title"]["text"] == "Revenue"
    assert "template" not in figure["layout"]
    assert out.artifacts["chart_table"]["row_count"] >= 2
    assert "table" not in out.artifacts  # the chart's data never replaces a query result


def test_make_chart_keeps_text_months_as_categories(
    registry: ToolRegistry, ctx: ToolContext
) -> None:
    sql = (
        "SELECT strftime(order_date, '%Y-%m') AS order_month, SUM(revenue) AS revenue "
        "FROM orders GROUP BY 1 ORDER BY 1"
    )
    out = registry.call(
        "make_chart", {"sql": sql, "chart_type": "line", "x": "order_month", "y": "revenue"}, ctx
    )
    assert out.ok, out.content
    assert out.artifacts["chart"]["layout"]["xaxis"]["type"] == "category"


def test_make_chart_histogram_without_y(registry: ToolRegistry, ctx: ToolContext) -> None:
    out = registry.call(
        "make_chart",
        {"sql": "SELECT revenue FROM orders", "chart_type": "histogram", "x": "revenue"},
        ctx,
    )
    assert out.ok, out.content
    assert out.artifacts["chart"]["data"][0]["type"] == "histogram"
    # Charts may plot more rows than the SQL row limit (1,000): all 4,000 orders here.
    assert out.artifacts["chart_table"]["row_count"] == 4000
    assert out.artifacts["chart_table"]["truncated"] is False


def test_make_chart_unknown_column(registry: ToolRegistry, ctx: ToolContext) -> None:
    out = registry.call(
        "make_chart",
        {"sql": "SELECT channel FROM orders", "chart_type": "bar", "x": "channel", "y": "nope"},
        ctx,
    )
    assert out.ok is False
    assert "nope" in json.loads(out.content)["error"]


def test_make_chart_rejects_bad_chart_type(registry: ToolRegistry, ctx: ToolContext) -> None:
    out = registry.call(
        "make_chart", {"sql": "SELECT 1 AS a", "chart_type": "radar", "x": "a", "y": "a"}, ctx
    )
    assert out.ok is False
