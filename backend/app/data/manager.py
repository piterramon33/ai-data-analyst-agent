"""Keeps the open data sources (in memory) and creates new ones."""

from __future__ import annotations

import re
import shutil
import threading
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from app.config import Settings
from app.data.sources import (
    DataSource,
    DataSourceError,
    DuckDBSource,
    PostgresSource,
    SQLiteSource,
    mask_url,
)

SAMPLE_ID = "sample"
SAMPLE_LABEL = "Sample: e-commerce sales (2025)"
SAMPLE_FILES = ("orders.csv", "customers.csv", "products.csv")
UPLOAD_SUFFIXES = {".csv", ".tsv", ".txt", ".xlsx", ".xlsm", ".xls"}

EXAMPLE_QUESTIONS = [
    "What were total revenue and orders by month in 2025?",
    "Which 5 product categories generate the most revenue?",
    "Which countries have the highest average order value?",
    "Show summary statistics of order values with Python.",
    "How does revenue split between sales channels?",
]


class SourceNotFound(KeyError):
    pass


class SourceManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.data_dir = Path(settings.data_dir).resolve()
        self._sources: dict[str, DataSource] = {}
        self._lock = threading.Lock()

    # -- lookup ------------------------------------------------------------------

    def get(self, source_id: str) -> DataSource:
        with self._lock:
            source = self._sources.get(source_id)
        if source is None:
            if source_id == SAMPLE_ID:
                return self.load_sample()
            raise SourceNotFound(source_id)
        return source

    def list(self) -> list[DataSource]:
        with self._lock:
            return list(self._sources.values())

    def _add(self, source: DataSource) -> DataSource:
        with self._lock:
            old = self._sources.pop(source.id, None)
            self._sources[source.id] = source
        if old is not None:
            old.close()
        return source

    # -- creation ----------------------------------------------------------------

    def load_sample(self) -> DataSource:
        with self._lock:
            if SAMPLE_ID in self._sources:
                return self._sources[SAMPLE_ID]
        db_path = self.data_dir / "sources" / "sample.duckdb"
        if db_path.exists():
            try:
                source = DuckDBSource(SAMPLE_ID, SAMPLE_LABEL, db_path)
                if {Path(f).stem for f in SAMPLE_FILES} <= set(source.table_names()):
                    return self._add(source)
                source.close()  # incomplete: an earlier first start was cut off
            except DataSourceError:
                pass
            db_path.unlink(missing_ok=True)
        folder = Path(self.settings.sample_data_dir) / "ecommerce"
        files = [folder / name for name in SAMPLE_FILES]
        missing = [f.name for f in files if not f.exists()]
        if missing:
            raise DataSourceError(f"Sample data missing: {', '.join(missing)} in {folder}")
        return self._add(DuckDBSource.from_files(SAMPLE_ID, SAMPLE_LABEL, files, db_path))

    def add_upload(self, files: list[tuple[str, bytes]]) -> DataSource:
        if not files:
            raise DataSourceError("No files were uploaded.")
        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        source_id = f"upl_{uuid.uuid4().hex[:10]}"
        folder = self.data_dir / "uploads" / source_id
        folder.mkdir(parents=True, exist_ok=True)
        saved: list[Path] = []
        try:
            for filename, content in files:
                name = Path(filename or "upload.csv").name
                suffix = Path(name).suffix.lower()
                if suffix not in UPLOAD_SUFFIXES:
                    raise DataSourceError(
                        f"{name}: unsupported file type. Upload .csv, .tsv or .xlsx files."
                    )
                if len(content) > max_bytes:
                    raise DataSourceError(
                        f"{name} is larger than the {self.settings.max_upload_mb} MB limit."
                    )
                safe = re.sub(r"[^0-9A-Za-z._-]+", "_", name) or f"file{suffix}"
                path = folder / safe
                n = 2
                while path.exists():  # another file of this upload already has this name
                    path = folder / f"{Path(safe).stem}_{n}{suffix}"
                    n += 1
                path.write_bytes(content)
                saved.append(path)
            label = ", ".join(Path(f).name for f, _ in files)
            db_path = self.data_dir / "sources" / f"{source_id}.duckdb"
            source = DuckDBSource.from_files(source_id, label, saved, db_path)
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return self._add(source)

    def connect_url(self, url: str, label: str | None = None) -> DataSource:
        if not self.settings.allow_database_urls:
            raise DataSourceError("Database connections are disabled on this server.")
        url = url.strip()
        scheme = url.split(":", 1)[0].lower()
        source_id = f"db_{uuid.uuid4().hex[:10]}"
        if scheme in {"sqlite", "sqlite3"}:
            path = re.sub(r"^sqlite3?:///?", "", url, flags=re.IGNORECASE)
            if re.match(r"^/[A-Za-z]:[/\\]", path):  # sqlite:///C:/path on Windows
                path = path[1:]
            if not path:
                raise DataSourceError("SQLite URL needs a file path: sqlite:///path/to/file.db")
            source: DataSource = SQLiteSource(source_id, label or Path(path).name, Path(path))
        elif scheme in {"postgres", "postgresql", "postgresql+psycopg", "postgresql+psycopg2"}:
            normalized = re.sub(r"^[a-z0-9+]+://", "postgresql://", url, flags=re.IGNORECASE)
            source = PostgresSource(source_id, label or mask_url(normalized), normalized)
        else:
            raise DataSourceError(
                "Unsupported database URL. Use sqlite:///path/to/file.db or "
                "postgresql://user:password@host:5432/dbname"
            )
        return self._add(source)

    def remove(self, source_id: str) -> None:
        with self._lock:
            source = self._sources.pop(source_id, None)
        if source is None:
            raise SourceNotFound(source_id)
        source.close()

    def close_all(self) -> None:
        with self._lock:
            sources = list(self._sources.values())
            self._sources.clear()
        for source in sources:
            source.close()


def source_summary(source: DataSource) -> dict[str, Any]:
    """Public description of a source with its schema (passwords masked)."""
    tables = source.tables()
    return {
        **source.info(),
        "tables": [
            {
                "name": t.name,
                "row_count": t.row_count,
                "columns": [asdict(c) for c in t.columns],
            }
            for t in tables
        ],
    }
