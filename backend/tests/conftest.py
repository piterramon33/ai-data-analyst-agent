"""Shared fixtures. Everything runs offline with the fake provider and temp dirs."""

from __future__ import annotations

import csv
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from app.config import REPO_DIR, Settings
from app.data.manager import SourceManager
from app.data.sources import DataSource
from app.safety.sandbox import SubprocessSandbox

SAMPLE_DIR = REPO_DIR / "sample_data" / "ecommerce"


def make_settings(data_dir: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "llm_provider": "fake",
        "llm_model": "",
        "llm_fallback_to_fake": True,
        "anthropic_api_key": "",
        "openai_api_key": "",
        "gemini_api_key": "",
        "data_dir": data_dir,
        "sample_data_dir": REPO_DIR / "sample_data",
        "python_timeout_seconds": 20,
        "python_startup_timeout_seconds": 120,
        "python_memory_mb": 1024,
        "agent_max_steps": 8,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


@pytest.fixture(autouse=True)
def no_real_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """The providers also read these from the environment, so a key set on this computer
    would change results (and could reach a real API)."""
    for name in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def session_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("data")


@pytest.fixture(scope="session")
def settings(session_dir: Path) -> Settings:
    return make_settings(session_dir)


@pytest.fixture(scope="session")
def manager(settings: Settings) -> Iterator[SourceManager]:
    mgr = SourceManager(settings)
    yield mgr
    mgr.close_all()


@pytest.fixture(scope="session")
def sample(manager: SourceManager) -> DataSource:
    return manager.load_sample()


@pytest.fixture(scope="session")
def sandbox(session_dir: Path) -> SubprocessSandbox:
    return SubprocessSandbox(
        timeout_seconds=20,
        startup_timeout_seconds=120,
        memory_mb=1024,
        max_output_bytes=5000,
        base_dir=session_dir / "sandbox",
    )


@pytest.fixture(scope="session")
def sqlite_path(session_dir: Path) -> Path:
    """The sample dataset copied into a SQLite file."""
    path = session_dir / "shop.db"
    if path.exists():
        return path
    conn = sqlite3.connect(path)
    for name in ("orders", "customers", "products"):
        with (SAMPLE_DIR / f"{name}.csv").open(encoding="utf-8", newline="") as fh:
            rows = list(csv.reader(fh))
        header, data = rows[0], rows[1:]
        cols = ", ".join(f'"{c}"' for c in header)
        conn.execute(f'CREATE TABLE "{name}" ({cols})')
        marks = ", ".join("?" for _ in header)
        conn.executemany(f'INSERT INTO "{name}" VALUES ({marks})', data)
    conn.commit()
    conn.close()
    return path
