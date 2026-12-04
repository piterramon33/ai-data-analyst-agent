"""REST and SSE routes, through FastAPI's TestClient with the fake provider."""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services import Services
from tests.conftest import make_settings


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    settings = make_settings(tmp_path_factory.mktemp("api"))
    app = create_app(services=Services.build(settings))
    with TestClient(app) as test_client:  # runs the lifespan (loads the sample)
        yield test_client


def parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    frames = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        frames.append((lines["event"], json.loads(lines["data"])))
    return frames


# --------------------------------------------------------------------------- meta


def test_health(client: TestClient) -> None:
    assert client.get("/api/health").json() == {"status": "ok", "version": "0.1.0"}


def test_config_reports_demo_mode_and_limits(client: TestClient) -> None:
    data = client.get("/api/config").json()
    assert data["provider"] == "fake"
    assert data["demo_mode"] is True
    assert len(data["example_questions"]) == 5
    assert data["limits"]["max_steps"] == 8
    assert "anthropic" in data["providers"]


def test_openapi_documents_rest_and_sse(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    paths = schema["paths"]
    for path in (
        "/api/chat",
        "/api/chat/stream",
        "/api/sources",
        "/api/sources/upload",
        "/api/sources/connect",
        "/api/config",
    ):
        assert path in paths
    stream = paths["/api/chat/stream"]["post"]
    assert "text/event-stream" in stream["responses"]["200"]["content"]


def test_root_redirects_to_docs(client: TestClient) -> None:
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (302, 307)
    assert response.headers["location"] == "/docs"


# --------------------------------------------------------------------------- sources


def test_sample_source_is_loaded_at_startup(client: TestClient) -> None:
    sources = client.get("/api/sources").json()
    sample = next(s for s in sources if s["id"] == "sample")
    tables = {t["name"]: t for t in sample["tables"]}
    assert set(tables) == {"customers", "orders", "products"}
    assert tables["orders"]["row_count"] == 4000
    assert client.post("/api/sources/sample").json()["id"] == "sample"


def test_upload_csv_and_xlsx(client: TestClient) -> None:
    csv_bytes = b"region,amount,day\nnorth,10,2025-01-01\nsouth,20,2025-01-02\n"
    frame = pd.DataFrame({"product": ["a", "b"], "units": [3, 4]})
    xlsx = io.BytesIO()
    frame.to_excel(xlsx, index=False, sheet_name="stock")
    response = client.post(
        "/api/sources/upload",
        files=[
            ("files", ("sales.csv", csv_bytes, "text/csv")),
            ("files", ("inventory.xlsx", xlsx.getvalue(), "application/octet-stream")),
        ],
    )
    assert response.status_code == 200, response.text
    source = response.json()
    assert source["kind"] == "duckdb"
    tables = {t["name"]: t for t in source["tables"]}
    assert tables["sales"]["row_count"] == 2
    assert len(tables) == 2
    columns = {c["name"]: c["type"] for c in tables["sales"]["columns"]}
    assert columns["day"] == "DATE"

    # Ask about the uploaded data (the fake provider previews unknown tables).
    chat = client.post(
        "/api/chat", json={"question": "Show me the data", "source_id": source["id"]}
    )
    assert chat.status_code == 200
    body = chat.json()
    assert body["stop_reason"] == "end_turn"
    assert body["artifacts"]["table"]["row_count"] == 2

    assert client.delete(f"/api/sources/{source['id']}").status_code == 204
    assert client.get(f"/api/sources/{source['id']}").status_code == 404


def test_upload_rejects_unsupported_files(client: TestClient) -> None:
    response = client.post(
        "/api/sources/upload", files=[("files", ("evil.exe", b"MZ", "application/octet-stream"))]
    )
    assert response.status_code == 400
    assert "unsupported file type" in response.json()["detail"]


@pytest.mark.parametrize(
    ("name", "content"), [("empty.csv", b""), ("broken.xlsx", b"this is not a zip file")]
)
def test_upload_rejects_unreadable_files(client: TestClient, name: str, content: bytes) -> None:
    response = client.post(
        "/api/sources/upload", files=[("files", (name, content, "application/octet-stream"))]
    )
    assert response.status_code == 400
    assert name in response.json()["detail"]


def test_connect_sqlite(client: TestClient, sqlite_path: Path) -> None:
    url = "sqlite:///" + sqlite_path.as_posix()
    response = client.post("/api/sources/connect", json={"url": url, "label": "shop"})
    assert response.status_code == 200, response.text
    source = response.json()
    assert source["kind"] == "sqlite"
    assert {t["name"] for t in source["tables"]} == {"customers", "orders", "products"}
    chat = client.post(
        "/api/chat",
        json={
            "question": "How does revenue split between sales channels?",
            "source_id": source["id"],
        },
    ).json()
    assert chat["stop_reason"] == "end_turn"
    assert chat["artifacts"]["chart"]


@pytest.mark.parametrize("url", ["mysql://u:p@h/db", "sqlite:///", "sqlite:///does/not/exist.db"])
def test_connect_rejects_bad_urls(client: TestClient, url: str) -> None:
    assert client.post("/api/sources/connect", json={"url": url}).status_code == 400


def test_connect_can_be_disabled(tmp_path: Path, sqlite_path: Path) -> None:
    settings = make_settings(tmp_path, allow_database_urls=False)
    with TestClient(create_app(services=Services.build(settings))) as locked:
        response = locked.post(
            "/api/sources/connect", json={"url": "sqlite:///" + sqlite_path.as_posix()}
        )
    assert response.status_code == 400
    assert "disabled" in response.json()["detail"]


def test_unknown_source(client: TestClient) -> None:
    assert client.get("/api/sources/nope").status_code == 404
    assert client.delete("/api/sources/nope").status_code == 404
    assert client.post("/api/chat", json={"question": "hi", "source_id": "nope"}).status_code == 404
    assert (
        client.post("/api/chat/stream", json={"question": "hi", "source_id": "nope"}).status_code
        == 404
    )


# --------------------------------------------------------------------------- chat


def test_chat_returns_answer_and_artifacts(client: TestClient) -> None:
    response = client.post(
        "/api/chat", json={"question": "Which 5 product categories generate the most revenue?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["stop_reason"] == "end_turn"
    assert body["answer"]
    assert body["artifacts"]["sql"]
    assert body["artifacts"]["table"]["row_count"] >= 5
    assert body["artifacts"]["chart"]["data"]
    assert body["events"][0]["type"] == "conversation"
    assert body["events"][-1]["type"] == "done"


def test_chat_validates_the_question(client: TestClient) -> None:
    assert client.post("/api/chat", json={"question": ""}).status_code == 422
    assert client.post("/api/chat", json={"question": "x" * 5000}).status_code == 422


def test_chat_stream_sends_server_sent_events(client: TestClient) -> None:
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"question": "What were total revenue and orders by month in 2025?"},
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        text = "".join(response.iter_text())
    frames = parse_sse(text)
    types = [t for t, _ in frames]
    assert types[0] == "conversation"
    assert types[1] == "start"
    assert {"step", "thinking", "tool_call", "tool_result"} <= set(types)
    assert types[-2:] == ["answer", "done"]
    for event_type, data in frames:
        assert data["type"] == event_type
    done = frames[-1][1]
    assert done["stop_reason"] == "end_turn"
    assert done["artifacts"]["chart"]


def test_conversation_id_carries_history(client: TestClient) -> None:
    first = client.post(
        "/api/chat", json={"question": "How does revenue split between sales channels?"}
    ).json()
    second = client.post(
        "/api/chat",
        json={
            "question": "Which countries have the highest average order value?",
            "conversation_id": first["conversation_id"],
        },
    ).json()
    assert second["conversation_id"] == first["conversation_id"]
    assert second["stop_reason"] == "end_turn"
