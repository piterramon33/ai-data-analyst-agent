"""SQL guard: allow exactly one read-only SELECT (or WITH ... SELECT) statement.

This is one of several layers. The guard parses the SQL with sqlglot in the source's
dialect and walks the whole syntax tree, so writes hidden inside a CTE
(``WITH x AS (DELETE ... RETURNING *) SELECT ...``), ``SELECT ... INTO`` and
row locks are rejected too. Functions that read files, run nested SQL strings or
touch server state are refused by name. The database connections are read-only
as well (DuckDB read-only with external access disabled, SQLite ``mode=ro``,
Postgres read-only transactions), so a gap in the guard alone does not allow writes.
"""

from __future__ import annotations

import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

_ALLOWED_ROOTS: tuple[type[exp.Expression], ...] = (
    exp.Select,
    exp.Union,
    exp.Intersect,
    exp.Except,
)

# Any of these anywhere in the tree means the statement is not a plain read.
_FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = tuple(
    getattr(exp, name)
    for name in (
        "Insert",
        "Update",
        "Delete",
        "Merge",
        "Create",
        "Drop",
        "Alter",
        "AlterTable",
        "Command",
        "Into",
        "Copy",
        "Set",
        "Pragma",
        "Transaction",
        "Commit",
        "Rollback",
        "Use",
        "Attach",
        "Detach",
        "LoadData",
        "TruncateTable",
        "Lock",
        "Grant",
        "Revoke",
        "Analyze",
        "Install",
        "Describe",
        "Show",
        "Kill",
    )
    if hasattr(exp, name)
)

# Functions that read or write files, run SQL given as a string, or change server state.
FORBIDDEN_FUNCTIONS: frozenset[str] = frozenset(
    {
        # DuckDB file and network readers
        "read_csv",
        "read_csv_auto",
        "read_parquet",
        "parquet_scan",
        "parquet_metadata",
        "parquet_schema",
        "parquet_file_metadata",
        "read_json",
        "read_json_auto",
        "read_json_objects",
        "read_ndjson",
        "read_ndjson_auto",
        "read_ndjson_objects",
        "read_text",
        "read_blob",
        "read_xlsx",
        "glob",
        "sniff_csv",
        "iceberg_scan",
        "delta_scan",
        "sqlite_scan",
        "sqlite_attach",
        "postgres_scan",
        "postgres_attach",
        "postgres_query",
        "mysql_scan",
        "mysql_query",
        "query",
        "query_table",
        "load_extension",
        "install_extension",
        # PostgreSQL server-side file access, nested queries and admin functions
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_stat_file",
        "pg_ls_logdir",
        "pg_ls_waldir",
        "pg_ls_tmpdir",
        "pg_ls_archive_statusdir",
        "lo_import",
        "lo_export",
        "lo_from_bytea",
        "lo_put",
        "lo_create",
        "lo_unlink",
        "dblink",
        "dblink_exec",
        "dblink_connect",
        "dblink_send_query",
        "set_config",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "pg_reload_conf",
        "pg_rotate_logfile",
        "pg_promote",
        "pg_switch_wal",
        "pg_create_restore_point",
        "pg_advisory_lock",
        "pg_advisory_xact_lock",
        "pg_sleep",
        "pg_sleep_for",
        "pg_sleep_until",
        "query_to_xml",
        "query_to_xml_and_xmlschema",
        "query_to_xmlschema",
        "cursor_to_xml",
        "cursor_to_xmlschema",
        # SQLite
        "readfile",
        "writefile",
        "edit",
        "fts3_tokenizer",
    }
)

# Table names that DuckDB would treat as a file path (replacement scans).
_FILE_LIKE = re.compile(
    r"[/\\]|^[a-z]+://|\.(csv|tsv|txt|parquet|json|jsonl|ndjson|xlsx?|db|duckdb|sqlite3?|gz|zst)$",
    re.IGNORECASE,
)


class SQLGuardError(ValueError):
    """The SQL was rejected by the guard."""


def _function_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.name).lower()
    return node.sql_name().lower()


def validate_select(sql: str, dialect: str = "duckdb") -> str:
    """Return the statement (trimmed, without a trailing semicolon) if it is a single
    read-only query, else raise ``SQLGuardError`` with a reason the model can act on."""
    text = (sql or "").strip()
    if not text:
        raise SQLGuardError("Empty SQL.")
    try:
        statements = [s for s in sqlglot.parse(text, read=dialect) if s is not None]
    except ParseError as exc:
        first = exc.errors[0]["description"] if exc.errors else str(exc)
        raise SQLGuardError(f"Could not parse the SQL ({dialect}): {first}") from exc
    if len(statements) != 1:
        raise SQLGuardError(
            f"Exactly one statement is allowed; got {len(statements)}. Remove extra statements."
        )
    root = statements[0]
    if not isinstance(root, _ALLOWED_ROOTS):
        kind = type(root).__name__.upper()
        raise SQLGuardError(
            f"Only read-only SELECT queries (optionally with WITH) are allowed; got {kind}."
        )
    for node in root.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            kind = type(node).__name__.upper()
            raise SQLGuardError(f"{kind} is not allowed: queries must be read-only.")
        if isinstance(node, exp.Func):
            name = _function_name(node)
            if name in FORBIDDEN_FUNCTIONS:
                raise SQLGuardError(f"Function {name}() is not allowed.")
        if (
            isinstance(node, exp.Table)
            and isinstance(node.this, exp.Identifier)
            and _FILE_LIKE.search(str(node.this.this))
        ):
            raise SQLGuardError(
                f"Table name {node.this.this!r} looks like a file path; only tables of "
                "the connected data source can be queried."
            )
    return text.rstrip().rstrip(";").rstrip()
