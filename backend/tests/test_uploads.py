"""Uploads that people really send: Excel exports, odd names, cut-off starts."""

from __future__ import annotations

import datetime as dt
import io
from collections.abc import Iterator
from pathlib import Path

import duckdb
import openpyxl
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


def test_codes_keep_their_leading_zeros_in_csv(uploads: SourceManager) -> None:
    text = (
        "cp,sku,branch,n,price,discount\n"
        '00123,"007", 01,1,10.5,0.25\n'
        "04567,120,,0,0.5,0\n"
        "90210,300,12,20,7,0.1\n"
    )
    source = uploads.add_upload([("codes.csv", text.encode())])
    assert rows(source) == [
        ["00123", "007", "01", 1, 10.5, 0.25],
        ["04567", "120", None, 0, 0.5, 0],
        ["90210", "300", "12", 20, 7, 0.1],
    ]


def test_codes_keep_their_leading_zeros_in_excel(uploads: SourceManager) -> None:
    book = openpyxl.Workbook()
    for row in (["cp", "n", "day"], ["00123", 1, dt.date(2025, 1, 2)], [4567, 2, None]):
        book.active.append(row)
    content = io.BytesIO()
    book.save(content)
    source = uploads.add_upload([("codes.xlsx", content.getvalue())])
    table = source.tables()[0].name
    result = source.execute(
        f"SELECT cp, n, strftime(day, '%Y-%m-%d') FROM \"{table}\"", limit=9, timeout=20
    )
    assert result.rows == [["00123", 1, "2025-01-02"], ["4567", 2, None]]


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("A,a,a_2,A", ["A", "a_3", "a_2", "A.1"]),
        ("x,X,x_2,X_2", ["x", "X_3", "x_2", "X_2_2"]),
        ("column_2,,b", ["column_2", "column_2_2", "b"]),
        ("a,b,c", ["a", "b", "c"]),
    ],
)
def test_repeated_column_names_are_numbered(
    uploads: SourceManager, header: str, expected: list[str]
) -> None:
    values = list(range(1, len(expected) + 1))
    content = f"{header}\n{','.join(map(str, values))}\n".encode()
    source = uploads.add_upload([("dup.csv", content)])
    assert columns(source) == [expected]
    assert rows(source) == [values]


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
