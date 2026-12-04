"""The SQL guard accepts single read-only queries and rejects everything else.

The last tests prove the second layer: even SQL that bypasses the guard cannot
write, because the connections themselves are read-only.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.data.sources import DataSource, DataSourceError, SQLiteSource
from app.safety.sql_guard import SQLGuardError, validate_select

ALLOWED = [
    ("duckdb", "SELECT 1"),
    ("duckdb", "select * from orders limit 5;"),
    ("duckdb", "WITH t AS (SELECT channel, SUM(revenue) r FROM orders GROUP BY 1) SELECT * FROM t"),
    ("duckdb", "SELECT 1 UNION ALL SELECT 2"),
    ("duckdb", "SELECT a FROM x INTERSECT SELECT a FROM y"),
    ("postgres", "SELECT date_trunc('month', created_at) AS m, count(*) FROM orders GROUP BY 1"),
    ("sqlite", "SELECT strftime('%Y-%m', order_date) AS m FROM orders"),
    ("duckdb", "SELECT 'DROP TABLE orders' AS harmless_string"),
]

BLOCKED = [
    # writes
    ("duckdb", "INSERT INTO orders VALUES (1)"),
    ("duckdb", "UPDATE orders SET revenue = 0"),
    ("duckdb", "DELETE FROM orders"),
    ("postgres", "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE"),
    # DDL
    ("duckdb", "CREATE TABLE x AS SELECT 1"),
    ("duckdb", "CREATE VIEW v AS SELECT 1"),
    ("duckdb", "DROP TABLE orders"),
    ("duckdb", "ALTER TABLE orders ADD COLUMN x INT"),
    ("postgres", "TRUNCATE orders"),
    # hidden writes
    ("postgres", "WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d"),
    ("postgres", "SELECT * INTO new_table FROM orders"),
    ("postgres", "SELECT * FROM orders FOR UPDATE"),
    # more than one statement
    ("duckdb", "SELECT 1; DROP TABLE orders"),
    ("duckdb", "SELECT 1; SELECT 2"),
    # side doors: files, extensions, settings, nested SQL
    ("duckdb", "COPY orders TO 'out.csv'"),
    ("duckdb", "ATTACH 'other.db' AS o"),
    ("duckdb", "INSTALL httpfs"),
    ("duckdb", "PRAGMA version"),
    ("duckdb", "SET threads = 1"),
    ("duckdb", "SELECT * FROM read_csv('/etc/passwd')"),
    ("duckdb", "SELECT * FROM read_text('C:/Windows/win.ini')"),
    ("duckdb", "SELECT * FROM 'secrets.csv'"),
    ("duckdb", "SELECT * FROM glob('*')"),
    ("duckdb", "SELECT * FROM query('DROP TABLE orders')"),
    ("postgres", "SELECT pg_read_file('/etc/passwd')"),
    ("postgres", "SELECT query_to_xml('DELETE FROM orders', true, true, '')"),
    ("postgres", "SELECT set_config('default_transaction_read_only', 'off', false)"),
    ("sqlite", "SELECT load_extension('evil')"),
    # not a query
    ("duckdb", ""),
    ("duckdb", "   "),
    ("duckdb", "DESCRIBE orders"),
    ("duckdb", "this is not sql at all"),
]


@pytest.mark.parametrize(("dialect", "sql"), ALLOWED)
def test_allows_read_only_queries(dialect: str, sql: str) -> None:
    assert validate_select(sql, dialect)


def test_strips_trailing_semicolon() -> None:
    assert validate_select("SELECT 1;  ") == "SELECT 1"


@pytest.mark.parametrize(("dialect", "sql"), BLOCKED)
def test_blocks_writes_ddl_and_side_doors(dialect: str, sql: str) -> None:
    with pytest.raises(SQLGuardError):
        validate_select(sql, dialect)


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO orders (order_id) VALUES ('x')",
        "DELETE FROM orders",
        "DROP TABLE orders",
        "CREATE TABLE hacked (a INT)",
        "SELECT * FROM read_csv('secret.csv')",
        "COPY orders TO 'leak.csv'",
    ],
)
def test_duckdb_connection_is_read_only_even_without_the_guard(
    sample: DataSource, sql: str
) -> None:
    with pytest.raises(DataSourceError):
        sample.execute(sql, limit=10, timeout=10)
    # The data is untouched.
    assert sample.execute("SELECT COUNT(*) FROM orders", limit=1, timeout=10).rows == [[4000]]


def test_sqlite_connection_is_read_only_even_without_the_guard(sqlite_path: Path) -> None:
    source = SQLiteSource("t", "shop", sqlite_path)
    try:
        for sql in ("DELETE FROM orders", "DROP TABLE orders", "CREATE TABLE x (a)"):
            with pytest.raises(DataSourceError):
                source.execute(sql, limit=10, timeout=10)
        assert source.execute("SELECT COUNT(*) FROM orders", limit=1, timeout=10).rows == [[4000]]
    finally:
        source.close()


def test_row_limit_is_enforced_while_fetching(sample: DataSource) -> None:
    result = sample.execute("SELECT * FROM orders", limit=7, timeout=10)
    assert result.row_count == 7
    assert result.truncated is True
    small = sample.execute("SELECT * FROM products", limit=1000, timeout=10)
    assert small.truncated is False
