"""Data sources the agent can query. Every query path is read-only.

- ``DuckDBSource``: uploaded CSV/Excel files and the sample dataset. Files are
  loaded into a DuckDB file by a short-lived writer connection; queries then use
  a separate read-only connection with external access disabled and the
  configuration locked, so SQL cannot read local files, attach databases or
  install extensions.
- ``SQLiteSource``: opened with ``mode=ro`` and ``PRAGMA query_only``.
- ``PostgresSource``: every query runs in a READ ONLY transaction with a
  ``statement_timeout``, through a server-side cursor so only the rows we keep
  are fetched.

Row limits are enforced while fetching (``fetchmany(limit + 1)``), not by
rewriting the SQL, and a ``truncated`` flag reports when rows were cut off.
"""

from __future__ import annotations

import csv
import datetime as dt
import decimal
import io
import math
import re
import sqlite3
import threading
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import duckdb
import pandas as pd


class DataSourceError(RuntimeError):
    """A query or connection failed; the message is safe to show to the model and user."""


@dataclass
class ColumnInfo:
    name: str
    type: str


@dataclass
class TableInfo:
    name: str
    row_count: int | None = None
    columns: list[ColumnInfo] = field(default_factory=list)


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list[Any]]
    truncated: bool = False
    duration_ms: int = 0

    @property
    def row_count(self) -> int:
        return len(self.rows)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=self.columns)


def to_jsonable(value: Any) -> Any:
    """Make a database value JSON-serializable."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, dt.timedelta):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{len(bytes(value))} bytes>"
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if hasattr(value, "item"):  # numpy scalars
        try:
            return to_jsonable(value.item())
        except (TypeError, ValueError):
            pass
    return str(value)


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def quote_table(name: str) -> str:
    """Quote a table name; ``schema.table`` becomes ``"schema"."table"``."""
    return ".".join(quote_ident(part) for part in name.split("."))


def mask_url(url: str) -> str:
    """Hide the password in a database URL."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return "<invalid url>"
    if parts.password is None:
        return url
    netloc = parts.netloc.replace(f":{parts.password}@", ":***@", 1)
    return urlunsplit(parts._replace(netloc=netloc))


class DataSource(ABC):
    """Interface for a queryable, read-only data source."""

    kind: str = "base"
    dialect: str = "duckdb"

    def __init__(self, source_id: str, label: str) -> None:
        self.id = source_id
        self.label = label
        self._tables_cache: list[TableInfo] | None = None

    @abstractmethod
    def list_tables(self) -> list[TableInfo]:
        """Tables (and views) with row counts and columns."""

    @abstractmethod
    def _run(self, sql: str, limit: int, timeout: float) -> QueryResult:
        """Execute an already-validated read-only query."""

    def execute(self, sql: str, *, limit: int, timeout: float) -> QueryResult:
        start = time.monotonic()
        result = self._run(sql, limit, timeout)
        result.rows = [[to_jsonable(v) for v in row] for row in result.rows]
        result.duration_ms = int((time.monotonic() - start) * 1000)
        return result

    def table_names(self) -> list[str]:
        return [t.name for t in self.tables()]

    def tables(self) -> list[TableInfo]:
        if self._tables_cache is None:
            self._tables_cache = self.list_tables()
        return self._tables_cache

    def describe_table(self, name: str, sample_rows: int = 5) -> dict[str, Any]:
        lookup = {t.name.lower(): t for t in self.tables()}
        table = lookup.get(name.lower())
        if table is None:
            available = ", ".join(self.table_names()) or "none"
            raise DataSourceError(f"Unknown table {name!r}. Available tables: {available}.")
        sample = self.execute(
            f"SELECT * FROM {quote_table(table.name)}", limit=max(0, sample_rows), timeout=15
        )
        return {
            "table": table.name,
            "row_count": table.row_count,
            "columns": [asdict(c) for c in table.columns],
            "sample_rows": {"columns": sample.columns, "rows": sample.rows},
        }

    def info(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "label": self.label, "dialect": self.dialect}

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release connections."""


# --------------------------------------------------------------------------- DuckDB


_READONLY_CONFIG = {
    "enable_external_access": False,
    "autoload_known_extensions": False,
    "autoinstall_known_extensions": False,
    "lock_configuration": True,
}


def safe_identifier(name: str, fallback: str = "table") -> str:
    ident = re.sub(r"[^0-9a-zA-Z_]+", "_", name.strip()).strip("_").lower()
    if not ident:
        ident = fallback
    if ident[0].isdigit():
        ident = f"t_{ident}"
    return ident[:60]


class DuckDBSource(DataSource):
    kind = "duckdb"
    dialect = "duckdb"

    def __init__(self, source_id: str, label: str, db_path: Path) -> None:
        super().__init__(source_id, label)
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        try:
            self._conn = duckdb.connect(str(self.db_path), read_only=True, config=_READONLY_CONFIG)
        except duckdb.Error as exc:
            raise DataSourceError(f"Could not open the DuckDB database: {exc}") from exc

    @classmethod
    def from_files(
        cls, source_id: str, label: str, files: list[Path], db_path: Path
    ) -> DuckDBSource:
        """Load CSV/TSV/XLSX files into a new DuckDB file, then open it read-only."""
        db_path.parent.mkdir(parents=True, exist_ok=True)
        used: set[str] = set()
        # Build next to the final path and rename at the end, so a start or upload that is
        # cut off never leaves a half-filled database under the final name.
        building = db_path.with_name(f"{db_path.stem}.partial{db_path.suffix}")
        building.unlink(missing_ok=True)
        building.with_name(f"{building.name}.wal").unlink(missing_ok=True)
        writer = duckdb.connect(str(building))
        try:
            for path in files:
                for table, frame in _read_tabular(path):
                    name = table
                    n = 2
                    while name in used:
                        name = f"{table}_{n}"
                        n += 1
                    used.add(name)
                    writer.register("_incoming", frame)
                    writer.execute(f"CREATE TABLE {quote_ident(name)} AS SELECT * FROM _incoming")
                    writer.unregister("_incoming")
        except Exception as exc:  # parsers raise many types (csv.Error, BadZipFile, ...)
            writer.close()
            building.unlink(missing_ok=True)
            if isinstance(exc, DataSourceError):
                raise
            detail = str(exc) or type(exc).__name__
            raise DataSourceError(f"Could not read {path.name}: {detail}") from exc
        writer.close()
        if not used:
            building.unlink(missing_ok=True)
            raise DataSourceError("No tables were found in the uploaded file(s).")
        building.replace(db_path)
        return cls(source_id, label, db_path)

    def list_tables(self) -> list[TableInfo]:
        with self._lock:
            cur = self._conn.cursor()
            names = [
                r[0]
                for r in cur.execute(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = 'main' ORDER BY table_name"
                ).fetchall()
            ]
            tables = []
            for name in names:
                cols = cur.execute(
                    "SELECT column_name, data_type FROM information_schema.columns "
                    "WHERE table_schema = 'main' AND table_name = ? ORDER BY ordinal_position",
                    [name],
                ).fetchall()
                count = cur.execute(f"SELECT COUNT(*) FROM {quote_ident(name)}").fetchone()
                tables.append(
                    TableInfo(
                        name=name,
                        row_count=int(count[0]) if count else None,
                        columns=[ColumnInfo(c, str(t)) for c, t in cols],
                    )
                )
            return tables

    def _run(self, sql: str, limit: int, timeout: float) -> QueryResult:
        with self._lock:
            cur = self._conn.cursor()
            timer = threading.Timer(timeout, cur.interrupt)
            timer.start()
            try:
                cur.execute(sql)
                columns = [d[0] for d in cur.description or []]
                rows = [list(r) for r in cur.fetchmany(limit + 1)] if columns else []
            except duckdb.InterruptException as exc:
                raise DataSourceError(f"Query timed out after {timeout:g} seconds.") from exc
            except duckdb.Error as exc:
                raise DataSourceError(str(exc).split("\n")[0][:500]) from exc
            finally:
                timer.cancel()
                cur.close()
        return QueryResult(columns=columns, rows=rows[:limit], truncated=len(rows) > limit)

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _encoding(data: bytes) -> str:
    """UTF-8, without the BOM that Excel puts at the start of "CSV UTF-8" files. Anything
    else is read as Windows-1252: Excel's plain "CSV" in most Western languages."""
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return "cp1252"
    return "utf-8-sig"


def _separator(text: str, suffix: str) -> str:
    """The separator that splits the header row into the most columns, or "," when none
    does: a file with one column. (Guessing from the text alone can pick a letter.)"""

    def width(sep: str) -> int:
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=sep)
        try:
            return len(next((row for row in reader if any(row)), []))
        except csv.Error:
            return 0

    best = max((",", ";", "\t", "|"), key=width)
    if width(best) <= 1 and suffix == ".txt":  # text tables aligned with spaces
        widths = {len(line.split()) for line in text.splitlines()[:50] if line.strip()}
        if len(widths) == 1 and widths.pop() > 1:
            return r"\s+"
    return best


def _read_tabular(path: Path) -> list[tuple[str, pd.DataFrame]]:
    suffix = path.suffix.lower()
    stem = safe_identifier(path.stem)
    if suffix in {".csv", ".tsv", ".txt"}:
        data = path.read_bytes()
        encoding = _encoding(data)
        start = data[:65536].decode(encoding, errors="replace")
        sep = "\t" if suffix == ".tsv" else _separator(start, suffix)
        read = partial(
            pd.read_csv,
            path,
            sep=sep,
            engine="python",
            encoding=encoding,
            encoding_errors="replace",
        )
        frame = read()
        if re.search(rb"(?<![\w.:/-])0[0-9]", data):  # skip the second read when it can't matter
            _keep_codes(frame, read(dtype=str))
        return [(stem, _clean_columns(frame))]
    if suffix in {".xlsx", ".xlsm", ".xls"}:
        out = []
        with pd.ExcelFile(path) as book:
            for sheet in book.sheet_names:
                frame = pd.read_excel(book, sheet_name=sheet)
                if frame.empty and len(frame.columns) == 0:
                    continue
                _keep_codes(frame, pd.read_excel(book, sheet_name=sheet, dtype=str))
                name = stem
                if len(book.sheet_names) > 1:
                    name = f"{stem}_{safe_identifier(str(sheet), 'sheet')}"
                out.append((name, _clean_columns(frame)))
        return out
    raise ValueError(f"Unsupported file type {suffix!r}; use .csv, .tsv or .xlsx.")


def _keep_codes(frame: pd.DataFrame, texts: pd.DataFrame) -> None:
    """Put back, as text, number columns that hold codes such as postal code 00123: as
    numbers they lose their leading zeros. ``texts`` is the same table read as text."""
    for col in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[col]):
            values = texts[col].dropna().astype(str).str.strip()
            if values.str.fullmatch(r"0[0-9]+").any():
                frame[col] = texts[col].str.strip().array


def _clean_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Give every column a name that is unique for SQL, which ignores upper/lower case."""
    names = []
    for i, col in enumerate(frame.columns):
        name = str(col).strip()
        if not name or name.lower().startswith("unnamed:"):
            name = f"column_{i + 1}"
        names.append(name)
    taken = {name.lower() for name in names}
    used: set[str] = set()
    cols = []
    for name in names:
        unique = name
        n = 2
        # The first column with a name keeps it; the others get the next free number.
        while unique.lower() in used or (unique != name and unique.lower() in taken):
            unique = f"{name}_{n}"
            n += 1
        used.add(unique.lower())
        cols.append(unique)
    frame = frame.copy()
    frame.columns = cols
    # Parse ISO-looking date columns so date functions work on them.
    for col in frame.columns:
        if frame[col].dtype == object or str(frame[col].dtype).startswith("str"):
            sample = frame[col].dropna().astype(str).head(50)
            if (
                len(sample)
                and sample.str.match(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2})?)?$").all()
            ):
                try:
                    parsed = pd.to_datetime(frame[col], errors="raise")
                except (ValueError, TypeError):
                    continue
                # Date-only values become DATE columns rather than midnight timestamps.
                if (parsed.dropna() == parsed.dropna().dt.normalize()).all():
                    frame[col] = parsed.dt.date
                else:
                    frame[col] = parsed
    return frame


# --------------------------------------------------------------------------- SQLite


class SQLiteSource(DataSource):
    kind = "sqlite"
    dialect = "sqlite"

    def __init__(self, source_id: str, label: str, path: Path) -> None:
        super().__init__(source_id, label)
        self.path = Path(path)
        if not self.path.is_file():
            raise DataSourceError(f"SQLite file not found: {self.path}")
        self._lock = threading.Lock()
        uri = f"{self.path.resolve().as_uri()}?mode=ro"
        try:
            self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            self._conn.execute("PRAGMA query_only = ON")
            self._conn.execute("SELECT name FROM sqlite_master LIMIT 1").fetchall()
        except sqlite3.Error as exc:
            raise DataSourceError(f"Could not open the SQLite database: {exc}") from exc

    def list_tables(self) -> list[TableInfo]:
        with self._lock:
            names = [
                r[0]
                for r in self._conn.execute(
                    "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') "
                    "AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
            ]
            tables = []
            for name in names:
                cols = self._conn.execute(f"PRAGMA table_info({quote_ident(name)})").fetchall()
                count = self._conn.execute(f"SELECT COUNT(*) FROM {quote_ident(name)}").fetchone()
                tables.append(
                    TableInfo(
                        name=name,
                        row_count=int(count[0]) if count else None,
                        columns=[ColumnInfo(c[1], c[2] or "ANY") for c in cols],
                    )
                )
            return tables

    def _run(self, sql: str, limit: int, timeout: float) -> QueryResult:
        deadline = time.monotonic() + timeout
        with self._lock:
            self._conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
            try:
                cur = self._conn.execute(sql)
                columns = [d[0] for d in cur.description or []]
                rows = [list(r) for r in cur.fetchmany(limit + 1)] if columns else []
                cur.close()
            except sqlite3.OperationalError as exc:
                if "interrupted" in str(exc).lower():
                    raise DataSourceError(f"Query timed out after {timeout:g} seconds.") from exc
                raise DataSourceError(str(exc)[:500]) from exc
            except sqlite3.Error as exc:
                raise DataSourceError(str(exc)[:500]) from exc
            finally:
                self._conn.set_progress_handler(None, 0)
        return QueryResult(columns=columns, rows=rows[:limit], truncated=len(rows) > limit)

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# --------------------------------------------------------------------------- Postgres


class PostgresSource(DataSource):
    kind = "postgres"
    dialect = "postgres"

    def __init__(self, source_id: str, label: str, url: str) -> None:
        super().__init__(source_id, label)
        self._url = url
        self.masked_url = mask_url(url)
        with self._connect(timeout=10) as conn:
            conn.execute("SELECT 1")

    def _connect(self, timeout: float) -> Any:
        import psycopg

        try:
            conn = psycopg.connect(
                self._url,
                connect_timeout=10,
                options=(
                    f"-c default_transaction_read_only=on "
                    f"-c statement_timeout={int(timeout * 1000)}"
                ),
            )
        except psycopg.Error as exc:
            raise DataSourceError(f"Could not connect to Postgres: {_pg_message(exc)}") from exc
        conn.read_only = True
        return conn

    def list_tables(self) -> list[TableInfo]:
        sql = (
            "SELECT c.table_schema, c.table_name, c.column_name, c.data_type "
            "FROM information_schema.columns c "
            "JOIN information_schema.tables t "
            "  ON t.table_schema = c.table_schema AND t.table_name = c.table_name "
            "WHERE c.table_schema NOT IN ('pg_catalog', 'information_schema') "
            "  AND c.table_schema NOT LIKE 'pg_toast%' "
            "ORDER BY c.table_schema, c.table_name, c.ordinal_position"
        )
        import psycopg

        tables: dict[str, TableInfo] = {}
        try:
            with self._connect(timeout=30) as conn:
                for schema, table, column, dtype in conn.execute(sql).fetchall():
                    name = table if schema == "public" else f"{schema}.{table}"
                    tables.setdefault(name, TableInfo(name=name)).columns.append(
                        ColumnInfo(column, dtype)
                    )
                counts = conn.execute(
                    "SELECT schemaname, relname, n_live_tup FROM pg_stat_user_tables"
                ).fetchall()
        except psycopg.Error as exc:
            raise DataSourceError(_pg_message(exc)) from exc
        for schema, table, n in counts:
            name = table if schema == "public" else f"{schema}.{table}"
            if name in tables:
                tables[name].row_count = int(n)  # estimate from statistics
        return list(tables.values())

    def _run(self, sql: str, limit: int, timeout: float) -> QueryResult:
        import psycopg

        try:
            with (
                self._connect(timeout) as conn,
                conn.transaction(),
                conn.cursor(name=f"q_{uuid.uuid4().hex[:8]}") as cur,
            ):
                cur.execute(sql)
                rows = [list(r) for r in cur.fetchmany(limit + 1)]
                columns = [d.name for d in cur.description or []]
        except psycopg.errors.QueryCanceled as exc:
            raise DataSourceError(f"Query timed out after {timeout:g} seconds.") from exc
        except psycopg.Error as exc:
            raise DataSourceError(_pg_message(exc)) from exc
        return QueryResult(columns=columns, rows=rows[:limit], truncated=len(rows) > limit)

    def info(self) -> dict[str, Any]:
        return {**super().info(), "url": self.masked_url}


def _pg_message(exc: Exception) -> str:
    return str(exc).strip().split("\n")[0][:500]
