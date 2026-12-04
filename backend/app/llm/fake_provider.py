"""Deterministic fake provider for tests and the offline demo.

It follows a fixed script per question: list the tables, describe the main table,
run a query (or Python), draw a chart, then write an answer from the real tool
results. For the bundled e-commerce sample it recognises the example questions;
for any other data it previews the first table. No network, no randomness.
"""

from __future__ import annotations

import json
from typing import Any

from app.config import Settings
from app.llm.base import STEP_LIMIT_NOTE, LLMProvider, LLMResponse, Message, ToolCall, ToolSpec

SAMPLE_TABLES = {"orders", "products", "customers"}
NOTE = "\n\n_Offline demo: this answer was written by the deterministic fake provider._"

SCRIPTS: dict[str, dict[str, Any]] = {
    "monthly": {
        "keywords": ("month", "trend", "over time"),
        "sql": (
            "SELECT SUBSTR(CAST(order_date AS VARCHAR), 1, 7) AS month,\n"
            "       ROUND(SUM(revenue), 2) AS revenue,\n"
            "       COUNT(*) AS orders\n"
            "FROM orders\nGROUP BY 1\nORDER BY 1"
        ),
        "chart": {"chart_type": "line", "x": "month", "y": "revenue", "title": "Revenue by month"},
    },
    "category": {
        "keywords": ("categor",),
        "sql": (
            "SELECT p.category,\n"
            "       ROUND(SUM(o.revenue), 2) AS revenue,\n"
            "       COUNT(*) AS orders\n"
            "FROM orders AS o\nJOIN products AS p ON o.product_id = p.product_id\n"
            "GROUP BY p.category\nORDER BY revenue DESC\nLIMIT 5"
        ),
        "chart": {
            "chart_type": "bar",
            "x": "category",
            "y": "revenue",
            "title": "Top 5 categories by revenue",
        },
    },
    "country": {
        "keywords": ("countr", "average order"),
        "sql": (
            "SELECT c.country,\n"
            "       ROUND(AVG(o.revenue), 2) AS avg_order_value,\n"
            "       COUNT(*) AS orders\n"
            "FROM orders AS o\nJOIN customers AS c ON o.customer_id = c.customer_id\n"
            "GROUP BY c.country\nORDER BY avg_order_value DESC\nLIMIT 10"
        ),
        "chart": {
            "chart_type": "bar",
            "x": "country",
            "y": "avg_order_value",
            "title": "Average order value by country",
        },
    },
    "stats": {
        "keywords": ("python", "statistic", "distribution", "describe"),
        "python": {
            "input_sql": "SELECT revenue, quantity, discount, channel FROM orders",
            "code": (
                "summary = df[['revenue', 'quantity', 'discount']].describe().round(2)\n"
                "print(summary)\n"
                "print()\n"
                "share = round((df['discount'] > 0).mean() * 100, 1)\n"
                "print('Share of orders with a discount:', share, '%')\n"
                "result = summary.reset_index().rename(columns={'index': 'statistic'})"
            ),
        },
        "chart": {
            "sql": "SELECT revenue FROM orders",
            "chart_type": "histogram",
            "x": "revenue",
            "title": "Distribution of order values",
        },
    },
    "channel": {
        "keywords": ("channel",),
        "sql": (
            "SELECT channel,\n"
            "       ROUND(SUM(revenue), 2) AS revenue,\n"
            "       COUNT(*) AS orders\n"
            "FROM orders\nGROUP BY channel\nORDER BY revenue DESC"
        ),
        "chart": {
            "chart_type": "pie",
            "x": "channel",
            "y": "revenue",
            "title": "Revenue share by channel",
        },
    },
}


def _money(value: Any) -> str:
    try:
        return f"${float(value):,.2f}"
    except (TypeError, ValueError):
        return str(value)


def _quote(name: str) -> str:
    return ".".join('"' + part.replace('"', '""') + '"' for part in name.split("."))


def _json(content: str) -> dict[str, Any]:
    try:
        data = json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    columns = result.get("columns") or []
    return [dict(zip(columns, row, strict=False)) for row in result.get("rows") or []]


class FakeProvider(LLMProvider):
    name = "fake"
    default_model = "fake-analyst-1"

    @classmethod
    def from_settings(cls, settings: Settings) -> FakeProvider:
        return cls(settings.llm_model or None)

    async def complete(
        self, *, system: str, messages: list[Message], tools: list[ToolSpec], max_tokens: int
    ) -> LLMResponse:
        if messages and messages[-1].role == "user" and messages[-1].content == STEP_LIMIT_NOTE:
            return self._answer("I ran out of steps before finishing the analysis." + NOTE)
        last_user = max((i for i, m in enumerate(messages) if m.role == "user"), default=-1)
        question = messages[last_user].content if last_user >= 0 else ""
        turn = messages[last_user + 1 :]
        step = sum(1 for m in turn if m.role == "assistant")
        results = {m.tool_name: m for m in turn if m.role == "tool"}

        tables_msg = results.get("list_tables")
        tables = (
            [t["name"] for t in _json(tables_msg.content).get("tables", [])] if tables_msg else []
        )
        script = self._script(question) if SAMPLE_TABLES.issubset(tables) else None

        if step == 0:
            return self._call(step, "list_tables", {}, "Let me see which tables are available.")
        if not tables:
            return self._answer("I couldn't find any tables in this data source." + NOTE)
        main = "orders" if script else tables[0]
        if step == 1:
            return self._call(
                step,
                "describe_table",
                {"table": main, "sample_rows": 5},
                f"I'll inspect the columns of `{main}` before writing a query.",
            )

        if script is None:
            return self._generic(step, main, results)
        return self._scripted(step, script, results)

    # -- helpers -----------------------------------------------------------------

    @staticmethod
    def _script(question: str) -> dict[str, Any] | None:
        q = question.lower()
        for script in SCRIPTS.values():
            if any(k in q for k in script["keywords"]):
                return script
        return None

    @staticmethod
    def _call(step: int, name: str, args: dict[str, Any], thinking: str) -> LLMResponse:
        call = ToolCall(id=f"fake_call_{step}_{name}", name=name, arguments=args)
        return LLMResponse(text="", tool_calls=[call], stop_reason="tool_use", thinking=thinking)

    @staticmethod
    def _answer(text: str) -> LLMResponse:
        return LLMResponse(
            text=text,
            tool_calls=[],
            stop_reason="end_turn",
            thinking="I have what I need to answer.",
        )

    def _generic(self, step: int, table: str, results: dict[str, Message]) -> LLMResponse:
        if step == 2:
            sql = f"SELECT *\nFROM {_quote(table)}\nLIMIT 20"
            return self._call(
                step, "run_sql", {"sql": sql}, f"Let me preview a few rows of `{table}`."
            )
        sql_msg = results.get("run_sql")
        if sql_msg is None or sql_msg.is_error:
            error = sql_msg.content if sql_msg else "no result"
            return self._answer(f"The preview query failed: {error}" + NOTE)
        result = _json(sql_msg.content)
        columns = result.get("columns") or []
        return self._answer(
            f"Here is a preview of **{table}**: {len(result.get('rows') or [])} rows shown, "
            f"{len(columns)} columns ({', '.join(columns[:8])}"
            f"{'...' if len(columns) > 8 else ''}).\n\n"
            "The fake provider only previews data it doesn't recognise. Set `LLM_PROVIDER` "
            "(for example `anthropic`) and an API key to ask free-form questions." + NOTE
        )

    def _scripted(
        self, step: int, script: dict[str, Any], results: dict[str, Message]
    ) -> LLMResponse:
        python = script.get("python")
        if step == 2:
            if python:
                return self._call(
                    step,
                    "run_python",
                    dict(python),
                    "Summary statistics are easiest in pandas, so I'll run a short "
                    "Python analysis.",
                )
            return self._call(
                step, "run_sql", {"sql": script["sql"]}, "Now I can write the aggregation query."
            )
        if step == 3:
            chart = dict(script["chart"])
            chart.setdefault("sql", script.get("sql"))
            return self._call(step, "make_chart", chart, "A chart will make this easier to read.")
        source = results.get("run_python" if python else "run_sql")
        if source is None or source.is_error:
            return self._answer(
                f"The analysis step failed: {source.content if source else 'no result'}" + NOTE
            )
        data = _json(source.content)
        if python:
            data = data.get("result") or {}
        return self._answer(self._summarise(script, _rows(data)) + NOTE)

    @staticmethod
    def _summarise(script: dict[str, Any], rows: list[dict[str, Any]]) -> str:
        if not rows:
            return "The query returned no rows."
        if script is SCRIPTS["monthly"]:
            best = max(rows, key=lambda r: r["revenue"])
            worst = min(rows, key=lambda r: r["revenue"])
            total = sum(r["revenue"] for r in rows)
            orders = sum(r["orders"] for r in rows)
            return (
                f"Revenue peaked in **{best['month']}** at {_money(best['revenue'])} "
                f"({best['orders']} orders); the quietest month was **{worst['month']}** "
                f"at {_money(worst['revenue'])}.\n\n"
                f"Across all {len(rows)} months: {_money(total)} in revenue "
                f"from {orders:,} orders. "
                "The line chart shows a clear holiday peak in November and December."
            )
        if script is SCRIPTS["category"]:
            lead = rows[0]
            rest = ", ".join(f"{r['category']} ({_money(r['revenue'])})" for r in rows[1:])
            return (
                f"**{lead['category']}** generates the most revenue: {_money(lead['revenue'])} "
                f"from {lead['orders']:,} orders. The rest of the top 5: {rest}."
            )
        if script is SCRIPTS["country"]:
            lead, last = rows[0], rows[-1]
            return (
                f"**{lead['country']}** has the highest average order value at "
                f"{_money(lead['avg_order_value'])} ({lead['orders']:,} orders). "
                f"Of the {len(rows)} countries shown, {last['country']} is lowest at "
                f"{_money(last['avg_order_value'])}."
            )
        if script is SCRIPTS["channel"]:
            total = sum(r["revenue"] for r in rows) or 1
            parts = ", ".join(f"{r['channel']} {r['revenue'] / total:.0%}" for r in rows)
            lead = rows[0]
            return (
                f"**{lead['channel']}** brings in the most revenue ({_money(lead['revenue'])}, "
                f"{lead['revenue'] / total:.0%} of the total). Split by channel: {parts}."
            )
        stats = {r.get("statistic"): r for r in rows}
        mean = stats.get("mean", {}).get("revenue")
        median = stats.get("50%", {}).get("revenue")
        top = stats.get("max", {}).get("revenue")
        count = stats.get("count", {}).get("revenue")
        return (
            f"Across {int(count or 0):,} orders the average order value is {_money(mean)}, "
            f"with a median of {_money(median)} and a largest order of {_money(top)}. "
            "The mean sits well above the median, so a few large orders pull the average up; "
            "the histogram shows the long right tail."
        )
