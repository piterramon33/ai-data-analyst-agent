"""Uploads that people really send: Excel exports, odd names, cut-off starts."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import duckdb
import pytest

from app.data.manager import SourceManager
from app.data.sources import DataSource
from tests.conftest import make_settings


@pytest.fixture
def uploads(tmp_path: Path) -> Iterator[SourceManager]:
    manager = SourceManager(make_settings(tmp_path))
    yield manager
    manager.close_all()


def columns(source: DataSource) -> list[list[str]]:
    return [[c.name for c in t.columns] for t in source.tables()]


def rows(source: DataSource) -> list[list[object]]:
    table = source.tables()[0].name
    return source.execute(f'SELECT * FROM "{table}"', limit=100, timeout=20).rows


@pytest.mark.parametrize(
    ("first", "second"),
    [("report (1).csv", "report [1].csv"), ("\u58f2\u4e0a.csv", "\u9867\u5ba2.csv")],
)
def test_files_with_similar_names_do_not_overwrite_each_other(
    uploads: SourceManager, first: str, second: str
) -> None:
    source = uploads.add_upload([(first, b"x,y\n1,2\n"), (second, b"n,m\nana,1\n")])
    assert sorted(columns(source)) == [["n", "m"], ["x", "y"]]


def test_bom_is_not_part_of_the_first_column_name(uploads: SourceManager) -> None:
    source = uploads.add_upload([("sales.csv", "\ufeffproducto,monto\nT\u00e9,10\n".encode())])
    assert columns(source) == [["producto", "monto"]]
    assert rows(source) == [["T\u00e9", 10]]
