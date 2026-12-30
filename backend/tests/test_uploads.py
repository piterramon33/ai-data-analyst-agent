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


@pytest.mark.parametrize(
    ("name", "content", "expected"),
    [
        ("names.csv", b"nombre\nana\nbeto\ncarla\nana maria\n", ["nombre"]),
        ("comma.csv", b"a,b\n1,2\n", ["a", "b"]),
        ("semicolon.csv", b'"a, total";b;c\n1;2;3\n', ["a, total", "b", "c"]),
        ("pipe.csv", b"a|b\n1|2\n", ["a", "b"]),
        ("tabs.txt", b"a\tb\n1\t2\n", ["a", "b"]),
        ("tabs.tsv", b"a\tb\n1\t2\n", ["a", "b"]),
        ("spaces.txt", b"a  b\n1  2\n30 4\n", ["a", "b"]),
        ("lines.txt", b"note\nfirst line here\nsecond\n", ["note"]),
    ],
)
def test_separator_is_never_a_letter(
    uploads: SourceManager, name: str, content: bytes, expected: list[str]
) -> None:
    source = uploads.add_upload([(name, content)])
    assert columns(source) == [expected]
    assert source.tables()[0].row_count == len(content.splitlines()) - 1


def test_windows_1252_csv_keeps_its_accents(uploads: SourceManager) -> None:
    text = "a\u00f1o;ciudad;precio \u20ac\n2025;C\u00f3rdoba;10\n"
    source = uploads.add_upload([("ventas.csv", text.encode("cp1252"))])
    assert columns(source) == [["a\u00f1o", "ciudad", "precio \u20ac"]]
    assert rows(source) == [[2025, "C\u00f3rdoba", 10]]


@pytest.mark.parametrize("tables", [[], ["orders"]])
def test_sample_left_incomplete_by_a_cut_off_start_is_rebuilt(
    tmp_path: Path, uploads: SourceManager, tables: list[str]
) -> None:
    path = tmp_path / "sources" / "sample.duckdb"
    path.parent.mkdir(parents=True)
    with duckdb.connect(str(path)) as conn:
        for table in tables:
            conn.execute(f"CREATE TABLE {table} (x INTEGER)")
    sample = uploads.load_sample()
    assert sample.table_names() == ["customers", "orders", "products"]
    assert all(t.row_count for t in sample.tables())


def test_a_cut_off_build_leaves_nothing_under_the_final_name(
    tmp_path: Path, uploads: SourceManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    def cut_off(path: Path) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("app.data.sources._read_tabular", cut_off)
    with pytest.raises(KeyboardInterrupt):
        uploads.load_sample()
    assert not (tmp_path / "sources" / "sample.duckdb").exists()
