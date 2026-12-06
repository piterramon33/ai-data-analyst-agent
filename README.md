# AI Data Analyst Agent

Ask questions about your CSV, Excel or SQL data in plain English, and get back the answer with the SQL, the Python, the result table and a chart.

## Features

- **Plain-English questions.** "Which 5 product categories generate the most revenue?" An agent inspects the schema, writes and runs the queries, and explains the result.
- **Your data, three ways.** Upload CSV/TSV/Excel files (loaded into DuckDB), connect a SQLite file or a Postgres database by URL, or start with the bundled e-commerce sample (4,000 orders, 600 customers, 33 products).
- **Everything shown, nothing hidden.** Each answer has tabs for the answer, every SQL query, the Python code and its output, the result table (downloadable as CSV) and an interactive Plotly chart.
- **Live agent trace.** Steps stream to the browser over Server-Sent Events as the agent lists tables, reads columns, runs SQL or Python, and draws a chart.
- **Read-only by design.** Queries pass a SQL validator and run on read-only connections with row limits and timeouts. Python runs in a separate, resource-limited process.
- **Swappable model provider.** Anthropic (default, `claude-sonnet-5-5`), OpenAI, Gemini, Ollama, or a deterministic offline `fake` provider for demos and tests. Pick one with two environment variables.
- **Follow-up questions.** The conversation keeps its history, so "now split that by channel" works.
- **Documented API.** REST + SSE endpoints with OpenAPI docs at `/docs`.

## Architecture

```mermaid
flowchart LR
    subgraph Browser
        UI["Next.js UI<br/>chat, schema browser,<br/>Answer/SQL/Python/Table/Chart tabs"]
    end

    subgraph Backend["FastAPI backend"]
        API["REST + SSE API<br/>/api/sources, /api/chat/stream"]
        Agent["Agent loop<br/>(step cap, tool calls)"]
        LLM["LLM provider layer<br/>anthropic, openai, gemini,<br/>ollama, fake"]
        Tools["Tool registry<br/>list_tables, describe_table,<br/>run_sql, run_python, make_chart"]
        Guard["SQL guard<br/>(sqlglot: one SELECT/WITH only)"]
        Sandbox["Python sandbox<br/>(subprocess, timeout,<br/>memory/CPU limits, audit hook)"]
    end

    subgraph Data["Data sources (read-only)"]
        Duck["DuckDB<br/>uploads + sample"]
        SQLite["SQLite file"]
        PG["Postgres"]
    end

    UI -- "fetch + SSE" --> API
    API --> Agent
    Agent <--> LLM
    Agent --> Tools
    Tools --> Guard --> Duck & SQLite & PG
    Tools --> Sandbox
    LLM -. "HTTPS" .-> Cloud["Model API<br/>(or local Ollama)"]
```

A question flows like this: the UI posts it to `/api/chat/stream`; the agent loop sends the conversation and the tool specs to the model; each tool call runs (SQL through the guard on a read-only connection, Python in the sandbox, charts with Plotly) and its result goes back to the model; every step streams to the browser until the model writes the final answer or the step cap is reached.

## Quickstart

### With Docker

```bash
cp .env.example .env        # optional: add ANTHROPIC_API_KEY for real answers
docker compose up --build
```

Open http://localhost:3000. The API and its docs are at http://localhost:8000/docs.

Without an API key the app runs in **demo mode**: a deterministic offline model answers the five example questions on the sample data, and a banner says so.

### Without Docker

Requirements: Python 3.12 with [uv](https://docs.astral.sh/uv/), and Node.js 20.9 or newer.

```bash
# Backend (http://localhost:8000)
cd backend
uv sync
uv run uvicorn app.main:app --reload --port 8000

# Frontend (http://localhost:3000), in a second terminal
cd frontend
npm install
npm run dev
```

The backend reads `.env` from the repository root (or `backend/.env`).

## Configuration

| Variable | Default | What it does |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | `anthropic`, `openai`, `gemini`, `ollama` or `fake` |
| `LLM_MODEL` | empty | Model ID. Empty uses the provider's default (`claude-sonnet-5-5` for Anthropic) |
| `LLM_FALLBACK_TO_FAKE` | `true` | If the provider's key is missing, use the offline fake provider and show a notice |
| `LLM_MAX_RETRIES` | `4` | Retries with backoff when the API connection drops or returns 429/5xx (Anthropic, OpenAI) |
| `ANTHROPIC_API_KEY` | empty | Anthropic key |
| `OPENAI_API_KEY` | empty | OpenAI key |
| `GEMINI_API_KEY` | empty | Google Gemini key |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server |
| `ANTHROPIC_EFFORT` | `medium` | Reasoning effort for Anthropic models (`low` to `max`) |
| `ANTHROPIC_REFUSAL_FALLBACK` | `default` | Server-side refusal fallback for Anthropic (`default` or `off`) |
| `AGENT_MAX_STEPS` | `8` | Model calls per question before the agent must answer |
| `LLM_MAX_TOKENS` | `16000` | Output token cap per model call |
| `SQL_ROW_LIMIT` | `1000` | Rows returned per query |
| `SQL_TIMEOUT_SECONDS` | `20` | Query timeout |
| `PYTHON_TIMEOUT_SECONDS` | `20` | Run time allowed for the analysis code |
| `PYTHON_STARTUP_TIMEOUT_SECONDS` | `60` | Extra time for the Python worker to start and import pandas |
| `PYTHON_MEMORY_MB` | `2048` | Memory limit of the Python worker |
| `PYTHON_MAX_OUTPUT_BYTES` | `20000` | Printed output kept per run |
| `MAX_UPLOAD_MB` | `50` | Maximum size per uploaded file |
| `ALLOW_DATABASE_URLS` | `true` | Allow connecting databases by URL (turn off for shared deployments) |
| `DATA_DIR` | `./var` | Where uploads, DuckDB files and sandbox scratch space live |
| `CORS_ORIGINS` | `http://localhost:3000` | Comma-separated origins allowed to call the API |
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | Where the browser reaches the API (baked into the frontend at build time) |

## Screenshots

_Screenshots to come. Planned captures:_

- The conversation with the live agent trace, on the sample data.
- The Chart tab for "What were total revenue and orders by month in 2025?".
- The Table and SQL tabs for the same answer.
- The data panel with an uploaded Excel file and its schema.

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Liveness |
| `GET` | `/api/config` | Provider, model, demo mode, example questions, limits |
| `GET` | `/api/sources` | Data sources and their schemas |
| `POST` | `/api/sources/sample` | Load the sample dataset |
| `POST` | `/api/sources/upload` | Upload CSV/TSV/Excel files (multipart field `files`) |
| `POST` | `/api/sources/connect` | Connect `sqlite:///path` or `postgresql://...` |
| `GET`, `DELETE` | `/api/sources/{id}` | Read one source, or remove it |
| `POST` | `/api/chat` | Ask a question; returns the answer, artifacts and all events as JSON |
| `POST` | `/api/chat/stream` | Ask a question; streams events (`text/event-stream`) |

Example:

```bash
curl -N -X POST http://localhost:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "How does revenue split between sales channels?", "source_id": "sample"}'
```

## Tests

```bash
cd backend
uv run pytest          # offline, with the fake provider; no API key needed
uv run ruff check . && uv run ruff format --check .

cd ../frontend
npx tsc --noEmit
npm run build
```

The suite covers the agent loop (including the step cap, tool errors, refusals and interrupted turns), each tool, the SQL guard (writes, DDL and side doors such as `COPY`, `ATTACH` and file-reading functions are rejected, and the connections refuse writes even without the guard), the Python sandbox (timeout, memory limit, blocked network, processes and files), the provider adapters' message translation, and every API route including the SSE stream.

## Extending

The core is built around small registries, so features can be added without forking:

- **LLM providers:** `app.llm.registry.register_provider(name, factory)`.
- **Agent tools:** subclass `app.agent.tools.Tool` and register it on the `ToolRegistry`.
- **Python execution:** implement `app.safety.sandbox.PythonSandbox` (for example a container-based runner).
- **Wiring:** `app.services.Services` holds the provider, sources, sandbox, tools and conversation store, and `create_app(services=...)` accepts a custom set.

## Security

This is a single-user tool for your own machine or for use behind your own access control. Read this before exposing it to anyone else.

**What is enforced**

- **SQL is read-only, in layers.** Every query is parsed with sqlglot and rejected unless it is a single `SELECT`/`WITH`/set operation with no write, DDL, `COPY`, `ATTACH`, `PRAGMA`, `SET`, locking clause or file-reading function anywhere in the tree. It then runs on a read-only connection: DuckDB opened read-only with external file access, extension loading and configuration changes disabled; SQLite opened with `mode=ro` and `query_only`; Postgres in a read-only session (`default_transaction_read_only`) with a `statement_timeout`. Results are capped at `SQL_ROW_LIMIT` rows and queries are interrupted after `SQL_TIMEOUT_SECONDS`.
- **Python runs in a separate process** started in isolated mode, with an empty environment (no API keys or database URLs), a temporary working directory that is deleted afterwards, a wall-clock timeout, capped output, and memory and CPU limits (a Job Object on Windows, which also forbids child processes; `setrlimit` on Linux and macOS). An audit hook inside the worker refuses sockets, subprocesses, `ctypes`, and file access outside the working directory and the Python installation.

**What is not enforced (known limits)**

- **The audit hook is not a security boundary.** It stops ordinary code and honest mistakes, but Python audit hooks can in principle be bypassed by determined code. There is no OS-level network block for the worker, and on Linux and macOS child processes are refused only by the hook. Treat `run_python` as safe for your own questions on your own machine, not for untrusted users; for those, run each execution in a container or VM with no network.
- **Database URLs are powerful.** A `sqlite:///` URL can open any SQLite file the backend can read, and a Postgres URL makes the server connect to any host it can reach. Set `ALLOW_DATABASE_URLS=false` on shared deployments. For Postgres, connect with a dedicated role that only has `SELECT` on the tables you want to expose: a read-only session blocks writes, but not expensive queries (bounded by the timeout) or extensions such as `dblink` that the role may be allowed to use.
- **No authentication.** Anyone who can reach the API can upload data, connect databases and spend your model credits. Put it behind your own auth or keep it on localhost.
- **Prompt injection.** Text inside your data reaches the model. The tools are read-only, so the worst case is a misleading answer or extra queries against the data you connected, not a change to it.
- **Storage.** Uploaded files and their DuckDB copies stay under `DATA_DIR` until you remove the source. They are not encrypted.
- **Live checks.** The Anthropic adapter was run against the live API with `claude-sonnet-5-5`: the sample questions, a follow-up and a CSV upload, streamed in the browser. The Postgres connector was run against a local PostgreSQL 17 server, both as a superuser and as a SELECT-only role: queries, Python and charts worked, writes were refused by the guard and by the read-only session (including writing functions such as `nextval()`), and the statement timeout and row limit held. The OpenAI, Gemini and Ollama adapters have unit tests for their translation code but have not been run against live services.

## Pro version

A Pro edition with more connectors, stronger isolation and team features is planned. [Learn more](https://example.com/ai-data-analyst-pro) (placeholder link).

## License

MIT. See [LICENSE](LICENSE).
